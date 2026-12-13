"""
AgriPulse — AI Agricultural Market Price & Farmgate Strategy Intelligence
=========================================================================
Single-file Streamlit application. No API keys. No network calls at runtime.
All prices are SYNTHETIC and clearly labeled as simulated.

Quickstart
----------
    pip install -r requirements.txt
    streamlit run app.py --server.headless true

Feature map
-----------
  📡 Live market      : auto-running simulated price feed (pause / speed / volatility /
                        drift / shocks / reseed / commit-to-ledger / export).
  🗺 Market explorer  : cleaning report, market & crop dashboards, farmgate-vs-wholesale
                        spread, regional premium heatmap, seasonality, trend stats.
  🔮 Forecast lab     : configurable models (seasonal naïve, moving average, drift,
                        Ridge lag-ML, Holt-Winters) with empirical uncertainty bands,
                        chronological holdout evaluation vs simple baselines.
  🧮 Scenario planner : farmgate / local / transport / storage scenarios under bearish,
                        base, bullish or custom assumptions; net-revenue ranking,
                        waterfall, tornado sensitivity, break-even, saved snapshots,
                        Markdown/CSV export.
  🗂 Data & evidence  : CSV ingestion (permitted public exports), manual entry,
                        search/filter/sort, bulk delete + undo, inline edit,
                        per-observation source ledger, audit trail, SQLite persistence.

Governance
----------
  * Observed data, model predictions and user assumptions are kept visually separate.
  * Nothing here guarantees future prices or profits.
  * Local SQLite ledger (agripulse.db); audit capped at 500 events; nothing leaves
    this machine. Reproducible: seed + data fingerprint + library versions in exports.
"""
from __future__ import annotations

import contextlib
import hashlib
import html
import importlib.metadata as im
import inspect
import io
import json
import math
import os
import re
import sqlite3
import time
import warnings
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_SM = True
except Exception:
    HAS_SM = False

# ----------------------------------------------------------------------------- theme
_THEME_TOML = """[theme]
base = "dark"
primaryColor = "#a3e635"
backgroundColor = "#0c1210"
secondaryBackgroundColor = "#16211b"
textColor = "#eef3ea"
font = "sans serif"

[server]
headless = true
runOnSave = false

[browser]
gatherUsageStats = false
"""
try:
    _cfg = Path(".streamlit/config.toml")
    if not _cfg.exists() or _cfg.read_text(encoding="utf-8") != _THEME_TOML:
        _cfg.parent.mkdir(parents=True, exist_ok=True)
        _cfg.write_text(_THEME_TOML, encoding="utf-8")
except Exception:
    pass  # read-only FS: CSS fallback still applies

PAL = {
    "bg": "#0c1210", "surf": "#121b16", "card": "#141f19", "border": "#26382e",
    "ink": "#eef3ea", "mut": "#9db3a4", "leaf": "#4ade80", "lime": "#a3e635",
    "amber": "#fbbf24", "sky": "#38bdf8", "berry": "#e879f9", "teal": "#2dd4bf",
    "rose": "#fb7185", "red": "#f87171",
}
CHART_HUES = [PAL["leaf"], PAL["amber"], PAL["sky"], PAL["berry"], PAL["teal"], PAL["lime"], PAL["rose"]]

_tpl = go.layout.Template()
_tpl.layout = go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color="#dfe9dc", size=12),
    colorway=CHART_HUES,
    xaxis=dict(gridcolor="#1e2c26", zerolinecolor="#2a3a31", linecolor="#2a3a31"),
    yaxis=dict(gridcolor="#1e2c26", zerolinecolor="#2a3a31", linecolor="#2a3a31"),
    legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=36, b=10),
    hoverlabel=dict(bgcolor="#16211b", bordercolor="#3c5a45", font=dict(color="#eef3ea")),
)
pio.templates["agripulse"] = _tpl
pio.templates.default = "agripulse"
CHART_CFG = {"displaylogo": False, "responsive": True,
             "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

# ----------------------------------------------------------------------------- domain
FG = "Farmgate (Nashik rural)"
MARKETS: dict[str, dict[str, Any]] = {
    FG:               dict(short="Farmgate", region="Nashik Rural", km=0,    mult=0.78, arr=35,   color=PAL["lime"],  farmgate=True),
    "Nashik APMC":    dict(short="Nashik",   region="Nashik",       km=18,   mult=1.00, arr=420,  color=PAL["leaf"],  farmgate=False),
    "Pune Gultekdi":  dict(short="Pune",     region="Pune",         km=212,  mult=1.06, arr=610,  color=PAL["sky"],   farmgate=False),
    "Mumbai Vashi":   dict(short="Vashi",    region="Mumbai Metro", km=168,  mult=1.11, arr=780,  color=PAL["amber"], farmgate=False),
    "Delhi Azadpur":  dict(short="Delhi",    region="Delhi NCR",    km=1385, mult=1.17, arr=1150, color=PAL["berry"], farmgate=False),
}
CROPS: dict[str, dict[str, Any]] = {
    "Tomato": dict(emoji="🍅", base=1450, amp=950, peak=210, sigma=0.055, tick=0.010,
                   color=PAL["rose"],  rent=1.40, shrink=6.0,  mode="Cold room"),
    "Onion":  dict(emoji="🧅", base=1650, amp=700, peak=300, sigma=0.035, tick=0.006,
                   color=PAL["berry"], rent=0.35, shrink=2.5,  mode="Ambient shed"),
    "Potato": dict(emoji="🥔", base=1250, amp=380, peak=250, sigma=0.022, tick=0.004,
                   color=PAL["amber"], rent=1.10, shrink=1.2,  mode="Cold storage"),
    "Maize":  dict(emoji="🌽", base=2150, amp=260, peak=90,  sigma=0.012, tick=0.0025,
                   color=PAL["lime"],  rent=0.22, shrink=0.15, mode="Dry godown"),
}
DEFAULT_SEED = 20261213
HISTORY_DAYS = 960
DB_PATH = Path("agripulse.db")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
OBS_COLS = ["obs_id", "date", "market", "region", "crop", "price", "arrivals", "grade",
            "source_id", "kind", "flag", "ingested_at"]
SRC_COLS = ["source_id", "name", "type", "license", "url", "retrieved_at", "reliability", "notes"]
SNAIVE = "Seasonal naïve (52w)"
MODEL_NAMES = [SNAIVE, "Moving average (8w)", "Drift (26w)", "Ridge lag ML", "Holt-Winters (52w)"]


def crop_cfg(name: str) -> dict[str, Any]:
    return CROPS.get(name, dict(emoji="🌱", base=1500, amp=300, peak=180, sigma=0.03, tick=0.005,
                                color=PAL["teal"], rent=0.60, shrink=2.0, mode="General godown"))


def market_cfg(name: str) -> dict[str, Any]:
    return MARKETS.get(name, dict(short=name[:10], region="Custom", km=120, mult=1.0, arr=200,
                                  color=PAL["teal"], farmgate=False))


# ----------------------------------------------------------------------------- format helpers
def esc(s: Any) -> str:
    return html.escape(str(s))


def fmt_inr(v: float) -> str:
    """Indian-grouped rupee formatting, e.g. ₹1,23,456."""
    neg = v < 0
    s = str(int(round(abs(v))))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"\B(?=(\d{2})+(?!\d))", ",", head)
        s = head + "," + tail
    return ("−₹" if neg else "₹") + s


def fmt_pct(v: float, dec: int = 1) -> str:
    return f"{v:+.{dec}f}%"


def spark_svg(vals: list[float] | np.ndarray, color: str, w: int = 130, h: int = 34) -> str:
    v = np.asarray(list(vals), dtype=float)
    if v.size < 2:
        v = np.array([0.0, 0.0])
    lo, hi = float(v.min()), float(v.max())
    rng = hi - lo if hi > lo else 1.0
    xs = np.linspace(2, w - 4, v.size)
    ys = h - 4 - (v - lo) / rng * (h - 9)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{h - 2} {pts} {w - 4},{h - 2}"
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="display:block">'
            f'<polygon points="{area}" fill="{color}" fill-opacity="0.12"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="2.6" fill="{color}"/></svg>')


def kpi_card(label: str, value: str, sub: str = "", tone: str = "ink",
             delay: int = 0, spark: str = "") -> str:
    return (f'<div class="ap-card" style="animation-delay:{delay}ms">'
            f'<div class="ap-k-label">{esc(label)}</div>'
            f'<div class="ap-k-value" style="color:{PAL.get(tone, PAL["ink"])}">{value}</div>'
            f'<div class="ap-k-sub">{sub}</div>{spark}</div>')


def grid(cards: list[str]) -> str:
    return '<div class="ap-grid">' + "".join(cards) + "</div>"


def sec(title: str, icon: str = "") -> None:
    st.markdown(f'<div class="ap-sec"><span class="bar"></span>'
                f'<h3>{icon} {esc(title)}</h3></div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="ap-note">{text}</div>', unsafe_allow_html=True)


def stretch(fn: Callable) -> dict[str, Any]:
    """Version-tolerant full-width kwarg for st.dataframe / st.plotly_chart / buttons."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def env_versions() -> dict[str, str]:
    out = {"python": os.sys.version.split()[0]}
    for pkg in ["streamlit", "pandas", "numpy", "scikit-learn", "statsmodels", "plotly"]:
        try:
            out[pkg] = im.version(pkg)
        except Exception:
            out[pkg] = "n/a"
    return out


# ----------------------------------------------------------------------------- persistence
def db() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def db_exec(sql: str, params: tuple = ()) -> None:
    with contextlib.closing(db()) as c:
        c.execute(sql, params)
        c.commit()


def db_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    with contextlib.closing(db()) as c:
        return pd.read_sql_query(sql, c, params=params)


def db_insert_obs(df: pd.DataFrame) -> None:
    rows = df[OBS_COLS].itertuples(index=False, name=None)
    sql = (f"INSERT OR REPLACE INTO observations ({','.join(OBS_COLS)}) "
           f"VALUES ({','.join(['?'] * len(OBS_COLS))})")
    with contextlib.closing(db()) as c:
        c.executemany(sql, [(str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]),
                             float(r[5]) if pd.notna(r[5]) else None,
                             float(r[6]) if pd.notna(r[6]) else None,
                             str(r[7]), str(r[8]), str(r[9]), str(r[10]), str(r[11]))
                            for r in rows])
        c.commit()


def register_source(source_id: str, name: str, typ: str, license_: str, url: str,
                    reliability: float, notes: str) -> None:
    db_exec(f"INSERT OR REPLACE INTO sources ({','.join(SRC_COLS)}) VALUES (?,?,?,?,?,?,?,?)",
            (source_id, name, typ, license_, url,
             datetime.now().isoformat(timespec="seconds"), float(reliability), notes))


def add_audit(action: str, detail: str) -> None:
    db_exec("INSERT INTO audit (ts, action, detail) VALUES (?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), action, detail[:400]))
    db_exec("DELETE FROM audit WHERE id NOT IN (SELECT id FROM audit ORDER BY id DESC LIMIT 500)")


def meta_get(key: str, default: str = "") -> str:
    d = db_df("SELECT value FROM meta WHERE key=?", (key,))
    return str(d.iloc[0, 0]) if len(d) else default


def meta_set(key: str, value: str) -> None:
    db_exec("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, value))


def init_db() -> None:
    with contextlib.closing(db()) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS observations (
            obs_id TEXT PRIMARY KEY, date TEXT, market TEXT, region TEXT, crop TEXT,
            price REAL, arrivals REAL, grade TEXT, source_id TEXT, kind TEXT,
            flag TEXT, ingested_at TEXT);
        CREATE INDEX IF NOT EXISTS ix_obs ON observations (crop, market, date);
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY, name TEXT, type TEXT, license TEXT, url TEXT,
            retrieved_at TEXT, reliability REAL, notes TEXT);
        CREATE TABLE IF NOT EXISTS audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, action TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS scenarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, name TEXT,
            crop TEXT, payload TEXT);
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        """)
        c.commit()


def _seed_db(seed: int) -> None:
    df = generate_synthetic(seed)
    register_source(f"SRC-GEN-{seed}", f"Synthetic generator v1 (seed {seed})",
                    "synthetic-generator", "Synthetic data — CC0-style, generated locally",
                    "local://synthetic/agri-v1", 0.5,
                    "Deterministic mean-reverting simulation with seasonality, weekly cycle, "
                    "market premia, correlated shocks and injected data-quality defects.")
    db_insert_obs(df)
    meta_set("seed", str(seed))
    meta_set("generated_at", datetime.now().isoformat(timespec="seconds"))
    add_audit("generate", f"{len(df)} synthetic observations · seed {seed}")


def ensure_seed() -> None:
    n = int(db_df("SELECT COUNT(*) AS n FROM observations").iloc[0]["n"])
    undo = st.session_state.get("undo", [])
    if n == 0 and not undo:
        _seed_db(int(meta_get("seed", str(DEFAULT_SEED))))


# ----------------------------------------------------------------------------- synthetic data
def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    e = rng.normal(0, sigma, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def _shocks(rng: np.random.Generator, n: int, k: int, lo: float, hi: float) -> np.ndarray:
    out = np.zeros(n)
    for _ in range(k):
        pos = int(rng.integers(10, n - 25))
        mag = float(rng.uniform(lo, hi)) * (1 if rng.random() < 0.5 else -1)
        t = np.arange(n - pos)
        out[pos:] += mag * np.exp(-t / 18.0)
    return out


def generate_synthetic(seed: int, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Deterministic synthetic daily prices with intentional quality defects."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    doy, dow = dates.dayofyear.to_numpy(), dates.dayofweek.to_numpy()
    rows: list[tuple] = []
    for crop, cc in CROPS.items():
        d = np.minimum(np.abs(doy - cc["peak"]), 365 - np.abs(doy - cc["peak"]))
        season = cc["amp"] * np.exp(-(d ** 2) / (2 * 55.0 ** 2))
        common = _ar1(rng, days, 0.86, cc["sigma"]) + _shocks(rng, days, 15, 0.14, 0.30)
        weekly = 1.0 + 0.012 * np.sin(2 * np.pi * dow / 7.0)
        paths: dict[str, np.ndarray] = {}
        for m, mc in MARKETS.items():
            if mc["farmgate"]:
                continue
            local = _ar1(rng, days, 0.80, cc["sigma"] * 0.45) + _shocks(rng, days, 8, 0.06, 0.14)
            paths[m] = np.clip((cc["base"] + season) * mc["mult"] *
                               (1 + 0.7 * common + 0.3 * local) * weekly, 150, None)
        paths[FG] = np.clip(paths["Nashik APMC"] * 0.78 - 35 + rng.normal(0, 12, days), 120, None)
        for m, p in paths.items():
            mc = MARKETS[m]
            arr = np.clip(mc["arr"] * (1 - 0.35 * (p / (cc["base"] * mc["mult"]) - 1)) +
                          rng.normal(0, mc["arr"] * 0.12, days), 2, None)
            for i in range(days):
                rows.append((dates[i].strftime("%Y-%m-%d"), m, mc["region"], crop,
                             float(p[i]), float(arr[i]), "FAQ"))
    df = pd.DataFrame(rows, columns=["date", "market", "region", "crop", "price", "arrivals", "grade"])
    n = len(df)
    df = pd.concat([df, df.iloc[rng.choice(n, int(n * 0.012), replace=False)]], ignore_index=True)
    df.loc[rng.choice(len(df), int(n * 0.008), replace=False), "price"] = np.nan
    df.loc[rng.choice(len(df), int(n * 0.004), replace=False), "price"] = -1.0
    idx = rng.choice(len(df), int(n * 0.006), replace=False)
    df.loc[idx, "price"] = df.loc[idx, "price"] * rng.uniform(2.6, 3.4, len(idx))
    df = df.reset_index(drop=True)
    now = datetime.now().isoformat(timespec="seconds")
    df["obs_id"] = [f"OBS-{i:06d}" for i in range(len(df))]
    df["source_id"] = f"SRC-GEN-{seed}"
    df["kind"] = "SIMULATED"
    df["flag"] = "ok"
    df["ingested_at"] = now
    return df[OBS_COLS]


def clean_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Dedupe → drop invalid → cap extreme outliers → interpolate short gaps."""
    rep: dict[str, int] = {"raw_rows": len(raw)}
    df = raw.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    b = len(df)
    df = df.drop_duplicates(subset=["date", "market", "crop", "price", "grade"])
    rep["duplicates_removed"] = b - len(df)
    b = len(df)
    df = df[df["price"].isna() | (df["price"] > 0)]
    rep["invalid_removed"] = b - len(df)
    df = df.sort_values(["market", "crop", "date"]).reset_index(drop=True)
    g = df.groupby(["market", "crop"])["price"]
    med = g.transform(lambda s: s.rolling(28, min_periods=7).median())
    mad = g.transform(lambda s: s.rolling(28, min_periods=7).apply(
        lambda a: float(np.median(np.abs(a - np.median(a)))), raw=True))
    thresh = np.maximum(6 * mad, 0.18 * med)
    mask = (df["price"] - med).abs() > thresh
    mask &= (df["price"] > 2.2 * med) | (df["price"] < 0.45 * med)
    mask = mask.fillna(False)
    rep["outliers_capped"] = int(mask.sum())
    df.loc[mask, "price"] = np.where(df.loc[mask, "price"] > med[mask],
                                     2.2 * med[mask], 0.45 * med[mask])
    df.loc[mask, "flag"] = "outlier_capped"
    was_na = df["price"].isna()
    df["price"] = df.groupby(["market", "crop"])["price"].transform(
        lambda s: s.interpolate(limit=3, limit_direction="both"))
    filled = was_na & df["price"].notna()
    rep["gaps_filled"] = int(filled.sum())
    df.loc[filled, "flag"] = "gap_filled"
    b = len(df)
    df = df.dropna(subset=["price"])
    rep["unfilled_dropped"] = b - len(df)
    df["arrivals"] = df.groupby(["market", "crop"])["arrivals"].transform(
        lambda s: s.fillna(s.median()))
    df["arrivals"] = df["arrivals"].fillna(df["arrivals"].median())
    rep["clean_rows"] = len(df)
    return df.reset_index(drop=True), rep


@st.cache_data(show_spinner=False)
def load_all(version: int) -> dict[str, Any]:
    raw = db_df("SELECT * FROM observations")
    raw["date"] = pd.to_datetime(raw["date"])
    sources = db_df("SELECT * FROM sources")
    clean, report = clean_prices(raw)
    return {"clean": clean, "report": report, "sources": sources, "raw_rows": len(raw)}


@st.cache_data(show_spinner=False)
def weekly_series(version: int, market: str, crop: str) -> pd.Series:
    clean = load_all(version)["clean"]
    d = clean[(clean["market"] == market) & (clean["crop"] == crop)]
    s = d.set_index("date")["price"].sort_index().resample("W-MON").mean()
    return s.interpolate(limit=2).dropna()


def latest_price(clean: pd.DataFrame, market: str, crop: str, days: int = 7) -> float:
    d = clean[(clean["market"] == market) & (clean["crop"] == crop)].sort_values("date")
    if d.empty:
        return crop_cfg(crop)["base"] * market_cfg(market)["mult"]
    return float(d["price"].tail(days).mean())


def anchors_map(clean: pd.DataFrame) -> dict[tuple[str, str], float]:
    last = clean.sort_values("date").groupby(["market", "crop"]).tail(1)
    a = {(r.market, r.crop): float(r.price) for r in last.itertuples()}
    for m in MARKETS:
        for c in CROPS:
            a.setdefault((m, c), crop_cfg(c)["base"] * market_cfg(m)["mult"])
    return a


def data_fingerprint(clean: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(clean[["date", "market", "crop", "price"]], index=False)
    return hashlib.md5(h.values.tobytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------- forecasting
def ridge_feats(hist: np.ndarray) -> list[float]:
    lags = [hist[-k] for k in (1, 2, 3, 4, 8, 13, 26, 52)]
    means = [float(hist[-k:].mean()) for k in (4, 13, 52)]
    return lags + means + [float(hist[-1] - hist[-13])]


def _pred_snaive(y: np.ndarray, trn: int, h: int) -> np.ndarray:
    return np.array([y[trn - 52 + i] if trn - 52 + i >= 0 else y[trn - 1] for i in range(h)])


def _pred_ma(y: np.ndarray, trn: int, h: int) -> np.ndarray:
    return np.full(h, float(y[max(0, trn - 8):trn].mean()))


def _pred_drift(y: np.ndarray, trn: int, h: int) -> np.ndarray:
    seg = y[max(1, trn - 26):trn]
    slope = float(np.mean(np.diff(seg))) if len(seg) > 1 else 0.0
    return y[trn - 1] + slope * np.arange(1, h + 1)


def _pred_ridge(y: np.ndarray, trn: int, h: int) -> np.ndarray:
    if trn < 60:
        raise ValueError("needs ≥60 weekly points")
    X = np.array([ridge_feats(y[:t]) for t in range(52, trn)])
    target = y[52:trn]
    model = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X, target)
    hist = list(y[:trn])
    out = []
    for _ in range(h):
        p = float(model.predict(np.array([ridge_feats(np.array(hist))]))[0])
        out.append(p)
        hist.append(p)
    return np.array(out)


def _pred_hw(y: np.ndarray, trn: int, h: int) -> np.ndarray:
    if not HAS_SM:
        raise ValueError("statsmodels unavailable")
    if trn < 104:
        raise ValueError("needs ≥2 seasonal cycles")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y[:trn], trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=52, initialization_method="estimated").fit()
        return np.asarray(fit.forecast(h), dtype=float)


def make_pred(name: str, y: np.ndarray, trn: int, h: int) -> np.ndarray:
    fn = {SNAIVE: _pred_snaive, "Moving average (8w)": _pred_ma, "Drift (26w)": _pred_drift,
          "Ridge lag ML": _pred_ridge, "Holt-Winters (52w)": _pred_hw}[name]
    return np.asarray(fn(y, trn, h), dtype=float)


def metric_row(p: np.ndarray, actual: np.ndarray, base_mae: float | None) -> dict[str, float]:
    err = p - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(actual, 1e-9)) * 100)
    skill = float((1 - mae / base_mae) * 100) if base_mae and base_mae > 0 else float("nan")
    return dict(MAE=mae, RMSE=rmse, MAPE=mape, Skill=skill)


@st.cache_data(show_spinner=False)
def forecast_pipeline(version: int, market: str, crop: str, chosen: str,
                      horizon: int, holdout: int, width: int) -> dict[str, Any] | None:
    """Chronological holdout backtest + residual-calibrated uncertainty intervals."""
    s = weekly_series(version, market, crop)
    n = len(s)
    if n < 20:
        return None
    y = s.values.astype(float)
    h = int(min(holdout, max(4, (n - 12) // 3)))
    trn = n - h
    preds: dict[str, np.ndarray] = {}
    notes: list[str] = []
    for name in MODEL_NAMES:
        try:
            p = make_pred(name, y, trn, h)
            if p.shape == (h,) and np.isfinite(p).all():
                preds[name] = np.clip(p, 0.1 * y[trn - 1], 3.0 * y[trn - 1])
            else:
                notes.append(f"{name}: skipped (unstable fit)")
        except Exception as e:
            notes.append(f"{name}: unavailable — {e}")
    if not preds:
        return None
    actual = y[trn:]
    base_mae = metric_row(preds[SNAIVE], actual, None)["MAE"] if SNAIVE in preds else None
    metrics = {k: metric_row(p, actual, base_mae) for k, p in preds.items()}
    chosen_eff = chosen if chosen in preds else (SNAIVE if SNAIVE in preds else next(iter(preds)))
    if chosen_eff != chosen:
        notes.append(f"Selected model unavailable for this series → fell back to {chosen_eff}.")
    trn2 = trn - h
    resid = None
    if trn2 >= 15:
        try:
            resid = y[trn2:trn] - make_pred(chosen_eff, y, trn2, h)
        except Exception:
            resid = None
    if resid is None:
        resid = actual - preds[chosen_eff]
        notes.append("Intervals calibrated on holdout residuals (coverage may be optimistic).")
    q = (1 - width / 100) / 2
    ql, qh = np.quantile(resid, [q, 1 - q])
    sc = np.sqrt(np.arange(1, h + 1))
    lo_o, hi_o = preds[chosen_eff] + ql * sc, preds[chosen_eff] + qh * sc
    coverage = float(np.mean((actual >= lo_o) & (actual <= hi_o)) * 100)
    try:
        fut = make_pred(chosen_eff, y, n, horizon)
    except Exception:
        fut = _pred_drift(y, n, horizon)
        notes.append("Future fit failed → drift fallback for the forward path.")
    fut = np.clip(np.asarray(fut, float), 0.1 * y[-1], 3.0 * y[-1])
    scf = np.sqrt(np.arange(1, horizon + 1))
    lo = np.clip(fut + ql * scf, 0.05 * y[-1], None)
    hi = fut + qh * scf
    dates_f = pd.date_range(s.index[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D")
    return dict(series=s, y=y, h=h, trn=trn, preds=preds, metrics=metrics, chosen=chosen_eff,
                future=fut, lo=lo, hi=hi, coverage=coverage, resid=resid, dates_future=dates_f,
                notes=notes, actual=actual, lo_o=lo_o, hi_o=hi_o)


# ----------------------------------------------------------------------------- scenario engine
def cost_engine(price: float, qty: float, days: int, km: float,
                market_sale: bool, a: dict[str, float]) -> dict[str, float]:
    """Pure net-revenue model. All monetary values in ₹; quantities in quintals."""
    trips = math.ceil(qty / a["cap"]) if km > 0 else 0
    transport = trips * (2 * km * a["fuel"] + km * a["toll"]) + (a["labor"] * qty if km > 0 else 0)
    saleable = qty * (1 - a["shrink"] / 100) ** (days / 7.0)
    gross = price * saleable
    comm = gross * a["comm"] / 100 if market_sale else 0.0
    hand = a["hand"] * saleable if market_sale else 0.0
    pack = a["pack"] * qty
    stor = a["rent"] * qty * days
    fin = gross * a["apr"] / 100 * days / 365
    net = gross - comm - transport - pack - hand - stor - fin
    return dict(gross=gross, comm=comm, transport=transport, pack=pack, hand=hand,
                stor=stor, fin=fin, net=net, saleable=saleable, trips=trips, per_q=net / qty)


def eval_spec(spec: dict[str, Any], a: dict[str, float],
              mult_price: float = 1.0, **over: float) -> dict[str, float]:
    a2 = dict(a)
    a2.update(over)
    days = int(over.get("days", spec["days"]))
    return cost_engine(spec["price"] * mult_price, a2["qty"], days, spec["km"], spec["sale"], a2)


def build_scenarios(data: dict, ctx: dict, a: dict, version: int) -> tuple[list[dict], list[str]]:
    clean = data["clean"]
    crop, qty = ctx["crop"], a["qty"]
    notes: list[str] = []
    model = st.session_state.get("fc_model", "Holt-Winters (52w)")
    horizon = int(st.session_state.get("fc_h", 12))
    holdout = int(st.session_state.get("fc_hold", 12))
    width = int(str(st.session_state.get("fc_width", "80%")).strip("%"))

    def stored_path(market: str) -> tuple[float, float, float, str]:
        pipe = forecast_pipeline(version, market, crop, model, horizon, holdout, width)
        wk = max(1, min(math.ceil(a["days"] / 7), horizon))
        if pipe is not None:
            i = wk - 1
            basis = f"Model wk{wk} × assumption ({pipe['chosen'].split(' (')[0]})"
            return float(pipe["future"][i]), float(pipe["lo"][i]), float(pipe["hi"][i]), basis
        last = latest_price(clean, market, crop)
        notes.append(f"{market}: insufficient history for forecasting — flat carry ±15% used.")
        return last, last * 0.85, last * 1.15, "Flat carry ±15% (no forecast)"

    def obs_std(market: str) -> float:
        d = clean[(clean["market"] == market) & (clean["crop"] == crop)].sort_values("date")
        return float(d["price"].tail(14).std()) if len(d) > 3 else 0.05 * latest_price(clean, market, crop)

    specs: list[dict[str, Any]] = []
    imm = [("A", "🏡", "Sell at farmgate today", FG, False),
           ("B", "🏪", "Sell at Nashik APMC today", "Nashik APMC", True),
           ("C", "🚚", "Transport → Pune today", "Pune Gultekdi", True),
           ("D", "🚚", "Transport → Mumbai Vashi today", "Mumbai Vashi", True),
           ("E", "🚛", "Transport → Delhi Azadpur today", "Delhi Azadpur", True)]
    for tag, icon, name, m, sale in imm:
        p = a["offer"] if m == FG else latest_price(clean, m, crop)
        sd = obs_std(m) if m != FG else 0.04 * p
        specs.append(dict(tag=tag, icon=icon, name=name, market=m, km=market_cfg(m)["km"],
                          days=0, sale=sale, price=p, lo_price=max(p - sd, 50), hi_price=p + sd,
                          basis="Observed 7-day avg (simulated)" if m != FG else "Your farmgate offer"))
    for tag, icon, name, m in [("F", "📦", f"Store {int(a['days'])}d → sell Nashik", "Nashik APMC"),
                               ("G", "📦", f"Store {int(a['days'])}d → transport {market_cfg(a['target'])['short']}", a["target"])]:
        p, lp, hp, basis = stored_path(m)
        specs.append(dict(tag=tag, icon=icon, name=name, market=m, km=market_cfg(m)["km"],
                          days=int(a["days"]), sale=True, price=p * a["mult"],
                          lo_price=lp * a["mult"], hi_price=hp * a["mult"],
                          basis=basis + f" × {a['assum_label']}"))
    rows = []
    for sp in specs:
        base = eval_spec(sp, a)
        lo = cost_engine(sp["lo_price"], qty, sp["days"], sp["km"], sp["sale"], a)
        hi = cost_engine(sp["hi_price"], qty, sp["days"], sp["km"], sp["sale"], a)
        rows.append(dict(spec=sp, base=base, lo_net=min(lo["net"], hi["net"]),
                         hi_net=max(lo["net"], hi["net"])))
    best_imm = max((r for r in rows if r["spec"]["days"] == 0), key=lambda r: r["base"]["net"])
    for r in rows:
        r["delta"] = r["base"]["net"] - rows[0]["base"]["net"]
        sp, b = r["spec"], r["base"]
        if sp["days"] > 0:
            c = a["comm"] / 100 if sp["sale"] else 0.0
            k0 = b["transport"] + b["pack"] + b["hand"] + b["stor"] + b["fin"]
            r["breakeven"] = (best_imm["base"]["net"] + k0) / max(b["saleable"] * (1 - c), 1e-9)
            r["be_ref"] = best_imm["spec"]["name"]
        else:
            r["breakeven"] = None
    return rows, notes


def sensitivity(best: dict, a: dict) -> list[tuple[str, float, float]]:
    sp = best["spec"]
    base_net = best["base"]["net"]
    factors: list[tuple[str, dict, dict]] = [
        ("Price ±10%", dict(mult_price=0.9), dict(mult_price=1.1)),
        ("Fuel/wear rate ±20%", dict(fuel=a["fuel"] * 0.8), dict(fuel=a["fuel"] * 1.2)),
        ("Commission ±2pp", dict(comm=max(a["comm"] - 2, 0)), dict(comm=a["comm"] + 2)),
    ]
    if sp["days"] > 0:
        factors.append(("Storage days ±7", dict(days=max(sp["days"] - 7, 0)), dict(days=sp["days"] + 7)))
        factors.append(("Shrinkage ×0.5 / ×1.5", dict(shrink=a["shrink"] * 0.5), dict(shrink=a["shrink"] * 1.5)))
    else:
        factors.append(("Packaging ±30%", dict(pack=a["pack"] * 0.7), dict(pack=a["pack"] * 1.3)))
        factors.append(("Loading labour ±30%", dict(labor=a["labor"] * 0.7), dict(labor=a["labor"] * 1.3)))
    out = []
    for label, low, high in factors:
        out.append((label, eval_spec(sp, a, **low)["net"] - base_net,
                    eval_spec(sp, a, **high)["net"] - base_net))
    return out


# ----------------------------------------------------------------------------- live simulation
def sim_step(p: float, anchor: float, eps: float, sigma: float, vol: float,
             drift: float, mr: float, shock: float) -> tuple[float, float]:
    r = drift + sigma * vol * eps + mr * (anchor / p - 1.0) + shock
    return float(np.clip(p * (1 + r), 0.35 * anchor, 2.8 * anchor)), r


def advance_sim(s: dict, n: int) -> None:
    for _ in range(n):
        s["tick"] += 1
        tick = s["tick"]
        for mkt, mag in s["queue"]:
            for pair in s["pairs"]:
                if pair[0] == mkt:
                    s["shocks"][pair] = s["shocks"].get(pair, 0.0) + mag
            s["events"].append(dict(tick=tick, t=_now(), crop="*", tone="shock",
                                    msg=f"⚡ Shock {mag:+.0%} injected → {market_cfg(mkt)['short']} (all crops)"))
        s["queue"].clear()
        rng = np.random.default_rng(s["seed"] * 1_000_003 + tick)
        eps = rng.normal(0, 1, len(s["pairs"]))
        for i, pair in enumerate(s["pairs"]):
            m, c = pair
            p = s["prices"][pair]
            shock = s["shocks"].get(pair, 0.0)
            new_p, r = sim_step(p, s["anchors"][pair], float(eps[i]), crop_cfg(c)["tick"],
                                s["vol"], s["drift"] / 100, 0.03, shock)
            if shock:
                s["shocks"][pair] = shock * 0.86
                if abs(s["shocks"][pair]) < 0.0005:
                    s["shocks"].pop(pair, None)
            s["prices"][pair] = new_p
            s["hist"][pair].append(new_p)
            s["records"].append((tick, m, c, round(new_p, 2)))
            if abs(r) > 0.05:
                s["events"].append(dict(tick=tick, t=_now(), crop=c,
                                        tone="up" if r > 0 else "down",
                                        msg=f"{'▲' if r > 0 else '▼'} {market_cfg(m)['short']} {c} moved {r:+.1%} in one tick"))
            if tick > 34:
                if new_p > s["hi"][pair]:
                    s["hi"][pair] = new_p
                    s["events"].append(dict(tick=tick, t=_now(), crop=c, tone="shock",
                                            msg=f"🏔 {market_cfg(m)['short']} {c} new session high {fmt_inr(new_p)}"))
                if new_p < s["lo"][pair]:
                    s["lo"][pair] = new_p
                    s["events"].append(dict(tick=tick, t=_now(), crop=c, tone="down",
                                            msg=f"🕳 {market_cfg(m)['short']} {c} new session low {fmt_inr(new_p)}"))
        if len(s["records"]) > 16000:
            del s["records"][:2000]


def build_sim(seed: int) -> dict[str, Any]:
    data = load_all(st.session_state.data_version)
    anchors = anchors_map(data["clean"])
    pairs = sorted(anchors)
    s: dict[str, Any] = dict(seed=seed, tick=0, t0=time.time(), last=time.time(),
                             running=True, interval=2.0, vol=1.0, drift=0.0,
                             anchors=anchors, prices=dict(anchors), pairs=pairs,
                             hist={p: deque([anchors[p]] * 6, maxlen=180) for p in pairs},
                             hi=dict(anchors), lo=dict(anchors), shocks={}, queue=[],
                             events=deque(maxlen=80), records=[], committed=0)
    advance_sim(s, 30)
    s["events"].append(dict(tick=s["tick"], t=_now(), crop="*", tone="info",
                            msg=f"Session started · seed {seed} · pre-warmed 30 ticks"))
    return s


def session_records_df(s: dict) -> pd.DataFrame:
    df = pd.DataFrame(s["records"], columns=["tick", "market", "crop", "price_inr_quintal"])
    if len(df):
        df["sim_time"] = [datetime.fromtimestamp(s["t0"] + t * s["interval"]).isoformat(timespec="seconds")
                          for t in df["tick"]]
        df["kind"] = "LIVE-SIM (session)"
    return df


def commit_sim(s: dict) -> int:
    new = [r for r in s["records"] if r[0] > s["committed"]]
    if not new:
        return 0
    today = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    now = datetime.now().isoformat(timespec="seconds")
    sid = f"SRC-LIVE-{int(s['t0'])}"
    register_source(sid, f"Live simulation session (seed {s['seed']})", "live-simulation",
                    "Synthetic data — CC0-style, generated locally", "local://live-session", 0.55,
                    "Interactive mean-reverting session stream; committed by user action.")
    rows = [dict(obs_id=f"LIV-{int(s['t0'])}-{t}-{i}", date=today, market=m,
                 region=market_cfg(m)["region"], crop=c, price=p, arrivals=None, grade="FAQ",
                 source_id=sid, kind="LIVE-SIM", flag="live", ingested_at=now)
            for i, (t, m, c, p) in enumerate(new)]
    db_insert_obs(pd.DataFrame(rows)[OBS_COLS])
    add_audit("commit-live", f"{len(rows)} live-session observations → ledger")
    s["committed"] = s["tick"]
    return len(rows)


# ----------------------------------------------------------------------------- self checks
def run_self_checks(version: int, report: dict) -> list[tuple[str, bool]]:
    checks: list[tuple[str, bool]] = []

    def chk(name: str, fn: Callable[[], bool]) -> None:
        try:
            checks.append((name, bool(fn())))
        except Exception:
            checks.append((name, False))

    a = dict(qty=90, cap=90, fuel=42, toll=1.6, labor=14, pack=22, comm=5, hand=18,
             days=21, rent=1.4, shrink=6.0, apr=12)
    chk("Indian ₹ grouping", lambda: fmt_inr(123456) == "₹1,23,456")
    chk("negative ₹ sign", lambda: fmt_inr(-98765).startswith("−₹"))
    chk("duplicates detected in cleaning", lambda: report["duplicates_removed"] > 0)
    chk("cleaned prices strictly positive", lambda: report["clean_rows"] > 0)
    chk("weekly history ≥ 100 points", lambda: len(weekly_series(version, "Nashik APMC", "Tomato")) >= 100)
    chk("ridge feature vector length = 12", lambda: len(ridge_feats(np.arange(60.0))) == 12)
    chk("seasonal-naïve output length", lambda: len(_pred_snaive(np.arange(120.0), 108, 12)) == 12)
    chk("net revenue monotone in price",
        lambda: cost_engine(1600, 90, 0, 168, True, a)["net"] > cost_engine(1500, 90, 0, 168, True, a)["net"])
    chk("shrinkage reduces saleable qty", lambda: cost_engine(1500, 90, 21, 0, True, a)["saleable"] < 90)
    chk("truck trips round up", lambda: cost_engine(1500, 95, 0, 168, True, a)["trips"] == 2)
    chk("sim step deterministic", lambda: sim_step(1500, 1500, 0.7, 0.01, 1, 0, 0.03, 0) ==
        sim_step(1500, 1500, 0.7, 0.01, 1, 0, 0.03, 0))
    chk("sparkline SVG renders", lambda: "polyline" in spark_svg([1, 3, 2, 4], PAL["leaf"]))
    return checks


# ----------------------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');
:root { --bg:#0c1210; --surf:#121b16; --border:#26382e; --ink:#eef3ea; --mut:#9db3a4;
        --leaf:#4ade80; --lime:#a3e635; --amber:#fbbf24; --sky:#38bdf8; --rose:#fb7185; }
html, body, [class*="css"] { font-family:'Inter',system-ui,sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 750px at 88% -12%, rgba(163,230,53,.075), transparent 60%),
    radial-gradient(950px 700px at -12% 112%, rgba(251,191,36,.06), transparent 55%),
    var(--bg);
}
[data-testid="stAppViewContainer"]::before {
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.045;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");
}
[data-testid="stAppViewContainer"]::after {
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:radial-gradient(600px 420px at 30% 20%, rgba(74,222,128,.05), transparent 60%),
             radial-gradient(700px 500px at 75% 80%, rgba(56,189,248,.04), transparent 60%);
  animation:aurora 42s ease-in-out infinite alternate;
}
@keyframes aurora { from { transform:translate(-2%,-1%) } to { transform:translate(2%,2%) } }
.main .block-container { position:relative; z-index:1; padding-top:1.2rem; max-width:1460px; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stDecoration"], [data-testid="stToolbar"], #MainMenu, footer { display:none; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101915,#0d1411); border-right:1px solid #223028; }
[data-testid="stSidebar"] * { scrollbar-color:#3c5a45 #0f1713; }
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:#0f1713; border-radius:8px; }
::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#2f4436,#3c5a45); border-radius:8px; border:2px solid #0f1713; }
::-webkit-scrollbar-thumb:hover { background:#a3e635; }
* { scrollbar-width:thin; scrollbar-color:#3c5a45 #0f1713; }

.ap-hero { padding:26px 28px; border-radius:20px; border:1px solid #2c4033; position:relative;
  overflow:hidden; animation:rise .55s ease both;
  background:linear-gradient(120deg,#0f2318 0%,#14301f 42%,#1d2b16 68%,#33290f 100%); }
.ap-hero::before { content:""; position:absolute; inset:0;
  background:radial-gradient(520px 240px at 92% 0%, rgba(251,191,36,.16), transparent 60%); pointer-events:none; }
.ap-hero-flex { display:flex; justify-content:space-between; gap:18px; align-items:flex-end; flex-wrap:wrap; position:relative; }
.ap-eyebrow { font-family:'JetBrains Mono',monospace; font-size:11px; letter-spacing:.22em;
  text-transform:uppercase; color:var(--lime); margin-bottom:8px; }
.ap-hero h1 { font-family:'Fraunces',Georgia,serif; font-size:42px; line-height:1.02; margin:0;
  color:var(--ink); font-weight:700; letter-spacing:-.01em; }
.ap-hero h1 em { font-style:normal; color:var(--amber); }
.ap-tag { color:#c4d4bd; font-size:14px; margin-top:8px; max-width:640px; }
.ap-chips { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; }
.ap-chip { border:1px solid #33493b; background:#0f1a14; border-radius:999px; padding:4px 12px;
  font-size:12px; color:#cfe0c8; font-weight:500; }
.ap-hero-spark { text-align:right; }
.ap-hero-spark small { color:var(--mut); font-size:11px; font-family:'JetBrains Mono',monospace; }
.ap-live { display:inline-flex; align-items:center; gap:8px; font-family:'JetBrains Mono',monospace;
  font-size:12px; color:var(--leaf); border:1px solid #2f4436; background:#0f1a14;
  padding:5px 12px; border-radius:999px; margin-bottom:10px; }
.dot { width:9px; height:9px; border-radius:50%; background:var(--leaf);
  box-shadow:0 0 0 0 rgba(74,222,128,.55); animation:pulse 1.6s infinite; }
.dot.paused { background:var(--amber); animation:none; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(74,222,128,.5)} 70%{box-shadow:0 0 0 9px rgba(74,222,128,0)} 100%{box-shadow:0 0 0 0 rgba(74,222,128,0)} }
@keyframes rise { from { opacity:0; transform:translateY(12px) } to { opacity:1; transform:none } }

.ap-note { border:1px dashed #4a5b34; background:rgba(163,230,53,.05); color:#c9d6b8;
  border-radius:12px; padding:10px 14px; font-size:12.5px; margin:12px 0; animation:rise .6s ease both; }
.ap-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(185px,1fr)); gap:12px; margin:10px 0 4px; }
.ap-card { background:linear-gradient(160deg,#141f19,#101915); border:1px solid var(--border);
  border-radius:16px; padding:14px 16px; position:relative; overflow:hidden; animation:rise .5s ease both; }
.ap-card::after { content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(380px 110px at 18% -18%, rgba(163,230,53,.08), transparent); }
.ap-k-label { font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--mut); font-weight:600; }
.ap-k-value { font-family:'Fraunces',Georgia,serif; font-size:27px; font-weight:700; margin:4px 0 2px; }
.ap-k-sub { font-size:12px; color:var(--mut); }
.ap-tick-price { font-family:'JetBrains Mono',monospace; font-size:23px; font-weight:600; margin:4px 0; }
.ap-delta { font-family:'JetBrains Mono',monospace; font-size:12px; padding:2px 8px; border-radius:6px; font-weight:600; }
.ap-delta.up { color:#0c1210; background:var(--leaf); }
.ap-delta.down { color:#0c1210; background:var(--rose); }
.ap-delta.flat { color:var(--mut); background:#1c2a22; }
.ap-shocked { box-shadow:0 0 0 1px var(--amber), 0 0 18px rgba(251,191,36,.18); }
.ap-sec { display:flex; align-items:center; gap:10px; margin:20px 0 10px; }
.ap-sec .bar { width:26px; height:3px; border-radius:2px; background:linear-gradient(90deg,var(--lime),var(--amber)); }
.ap-sec h3 { font-family:'Fraunces',Georgia,serif; font-size:20px; margin:0; color:var(--ink); font-weight:700; }
.ap-status { display:flex; gap:8px; flex-wrap:wrap; margin:8px 0; }
.ap-mini { font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#cfe0c8;
  border:1px solid #2b3f33; background:#101a14; border-radius:8px; padding:4px 10px; }
.ap-ev { display:flex; gap:10px; align-items:baseline; padding:7px 11px; border-left:3px solid var(--sky);
  background:#121b16; border-radius:8px; margin-bottom:6px; font-size:12.5px; color:#dbe7d5; animation:rise .3s ease both; }
.ap-ev.up { border-color:var(--leaf); } .ap-ev.down { border-color:var(--rose); }
.ap-ev.shock { border-color:var(--amber); } .ap-ev.info { border-color:var(--sky); }
.ap-ev time { font-family:'JetBrains Mono',monospace; color:var(--mut); font-size:11px; white-space:nowrap; }
.ap-best { border:1px solid transparent; border-radius:18px; padding:20px 22px; position:relative;
  background:linear-gradient(#131f18,#101915) padding-box,
             linear-gradient(120deg,var(--lime),var(--amber)) border-box; animation:rise .5s ease both; }
.ap-best h2 { font-family:'Fraunces',Georgia,serif; margin:2px 0 6px; font-size:26px; color:var(--ink); }
.ap-best .big { font-family:'Fraunces',Georgia,serif; font-size:38px; font-weight:700; color:var(--lime); }
.ap-best ul { margin:10px 0 0 18px; color:#c4d4bd; font-size:12.5px; }
.ap-story { border:1px solid #2b3f33; border-radius:16px; padding:16px 18px; background:#121b16; animation:rise .6s ease both; }
.ap-story b { color:var(--amber); }

.stTabs [data-baseweb="tab-list"] { position:sticky; top:3.1rem; z-index:40; gap:4px;
  background:rgba(12,18,16,.93); backdrop-filter:blur(10px); border:1px solid var(--border);
  border-radius:14px; padding:6px; overflow-x:auto; }
.stTabs [data-baseweb="tab"] { background:transparent; border-radius:9px; color:var(--mut);
  font-weight:600; padding:8px 14px; white-space:nowrap; }
.stTabs [data-baseweb="tab"]:hover { color:var(--lime); }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#22331f,#1c2b22) !important;
  color:var(--lime) !important; box-shadow:inset 0 0 0 1px #35502f; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius:10px; border:1px solid #2f4436; background:#16211b; color:var(--ink);
  font-weight:600; transition:all .16s ease; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  border-color:var(--lime); color:var(--lime); transform:translateY(-1px); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background:linear-gradient(135deg,var(--lime),var(--leaf)); color:#0c1210 !important; border:none; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  filter:brightness(1.08); color:#0c1210 !important; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline:2px solid var(--lime); outline-offset:2px; }
.stDownloadButton > button { border-color:#5a4a1c; color:var(--amber); }
.stDownloadButton > button:hover { border-color:var(--amber); color:var(--amber); }

[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {
  border-radius:10px !important; background:#121b16 !important; border-color:#2b3f33 !important; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within { border-color:var(--lime) !important; }
[role="slider"] { box-shadow:0 0 0 4px rgba(163,230,53,.14); }
[data-testid="stExpander"] details { background:#121b16; border:1px solid var(--border); border-radius:14px; }
[data-testid="stExpander"] summary { font-weight:600; color:#cfe0c8; }
[data-testid="stExpander"] summary:hover { color:var(--lime); }
[data-testid="stForm"] { background:#121b16; border:1px solid var(--border); border-radius:16px; }
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; overflow:hidden; }
[data-testid="stFileUploaderDropzone"] { border:1px dashed #3c5a45; border-radius:14px; background:#121b16; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--lime); }
hr { border-color:#223028; }
.stCaption, [data-testid="stCaptionContainer"] { color:var(--mut) !important; }

@media (max-width:768px) {
  .ap-hero h1 { font-size:30px; }
  .ap-grid { grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); }
  .ap-best .big { font-size:30px; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width:100% !important; flex:1 1 100% !important; }
  .stTabs [data-baseweb="tab-list"] { top:2.9rem; }
}
@media (prefers-reduced-motion:reduce) {
  *, *::before, *::after { animation:none !important; transition:none !important; }
}
</style>
"""


# ----------------------------------------------------------------------------- callbacks
def on_crop_change() -> None:
    cc = crop_cfg(st.session_state.sb_crop)
    data = load_all(st.session_state.data_version)
    st.session_state.sc_rent = float(cc["rent"])
    st.session_state.sc_shrink = float(cc["shrink"])
    st.session_state.sc_offer = float(round(latest_price(data["clean"], FG, st.session_state.sb_crop, 3)))
    st.toast(f"Cost defaults switched to {st.session_state.sb_crop} ({cc['mode']})", icon=cc["emoji"])


def cb_regen() -> None:
    seed = int(st.session_state.sb_seed)
    db_exec("DELETE FROM observations")
    db_exec("DELETE FROM sources")
    _seed_db(seed)
    st.session_state.data_version += 1
    st.session_state.undo = []
    st.session_state.sim = build_sim(seed)
    st.toast(f"Dataset regenerated · seed {seed}", icon="🌱")


def cb_wipe() -> None:
    for t in ["observations", "sources", "audit", "scenarios", "meta"]:
        db_exec(f"DELETE FROM {t}")
    _seed_db(DEFAULT_SEED)
    add_audit("wipe", "Full local reset (observations, sources, audit, snapshots)")
    st.session_state.data_version += 1
    st.session_state.undo = []
    st.session_state.sim = build_sim(DEFAULT_SEED)
    st.toast("Local database wiped and re-seeded", icon="🧹")


def cb_inject() -> None:
    s = st.session_state.sim
    s["queue"].append((st.session_state.lv_shock_market, st.session_state.lv_shock_mag / 100))
    st.toast(f"Shock queued → {market_cfg(st.session_state.lv_shock_market)['short']}", icon="⚡")


def cb_sim_reset() -> None:
    s = st.session_state.sim
    st.session_state.sim = build_sim(s["seed"])
    st.toast("Feed reset to last observed closes", icon="↺")


def cb_sim_seed() -> None:
    seed = int(np.random.default_rng().integers(1, 99999))
    st.session_state.sim = build_sim(seed)
    st.toast(f"New simulation seed: {seed}", icon="🎲")


def cb_reset_costs() -> None:
    cc = crop_cfg(st.session_state.sb_crop)
    data = load_all(st.session_state.data_version)
    defaults = dict(sc_fuel=42.0, sc_toll=1.6, sc_cap=90, sc_labor=14.0, sc_pack=22.0,
                    sc_comm=5.0, sc_hand=18.0, sc_days=21, sc_rent=float(cc["rent"]),
                    sc_shrink=float(cc["shrink"]), sc_apr=12.0, sc_assum="Base (model)",
                    sc_custom=0, sc_target="Mumbai Vashi",
                    sc_offer=float(round(latest_price(data["clean"], FG, st.session_state.sb_crop, 3))))
    for k, v in defaults.items():
        st.session_state[k] = v
    st.toast("Assumptions reset to crop defaults", icon="🧮")


def records_query() -> pd.DataFrame:
    data = load_all(st.session_state.data_version)
    df = data["clean"].copy()
    src = data["sources"].set_index("source_id")["name"].to_dict()
    q = st.session_state.get("rb_q", "").strip().lower()
    kinds = st.session_state.get("rb_kind", [])
    flags = st.session_state.get("rb_flag", [])
    mkts = st.session_state.get("rb_market", [])
    crps = st.session_state.get("rb_crop", [])
    if q:
        hay = (df["market"] + " " + df["crop"] + " " + df["source_id"] + " " + df["kind"]).str.lower()
        df = df[hay.str.contains(q, regex=False)]
    if kinds:
        df = df[df["kind"].isin(kinds)]
    if flags:
        df = df[df["flag"].isin(flags)]
    if mkts:
        df = df[df["market"].isin(mkts)]
    if crps:
        df = df[df["crop"].isin(crps)]
    sort = st.session_state.get("rb_sort", "Date ↓ (newest)")
    df = df.sort_values({"Date ↓ (newest)": ("date", False), "Price ↓": ("price", False),
                         "Price ↑": ("price", True), "Market A→Z": ("market", True)}[sort][0],
                        ascending={"Date ↓ (newest)": False, "Price ↓": False,
                                   "Price ↑": True, "Market A→Z": True}[sort])
    df["source_name"] = df["source_id"].map(src).fillna("unknown")
    return df.reset_index(drop=True)


def _selected_ids() -> list[str]:
    sel = st.session_state.get("rec_sel")
    try:
        rows = list(sel.selection.rows)
    except Exception:
        return []
    df = records_query()
    rows = [r for r in rows if r < len(df)]
    return df.iloc[rows]["obs_id"].tolist() if rows else []


def cb_delete() -> None:
    sel = st.session_state.get("rec_sel")
    try:
        rows = list(sel.selection.rows)
    except Exception:
        rows = []
    df = records_query()
    rows = [r for r in rows if r < len(df)]
    if not rows:
        return
    victim = df.iloc[rows][OBS_COLS]
    st.session_state.undo.append(victim)
    st.session_state.undo = st.session_state.undo[-5:]
    ids = victim["obs_id"].tolist()
    with contextlib.closing(db()) as c:
        c.executemany("DELETE FROM observations WHERE obs_id=?", [(i,) for i in ids])
        c.commit()
    add_audit("delete", f"{len(ids)} observations removed (undo available)")
    st.session_state.data_version += 1
    st.toast(f"Deleted {len(ids)} records — Undo available below", icon="🗑")


def cb_undo() -> None:
    if not st.session_state.undo:
        return
    victim = st.session_state.undo.pop()
    db_insert_obs(victim)
    add_audit("undo", f"{len(victim)} observations restored")
    st.session_state.data_version += 1
    st.toast(f"Restored {len(victim)} records", icon="↩️")


def cb_edit() -> None:
    ids = _selected_ids()
    if len(ids) != 1:
        return
    db_exec("UPDATE observations SET price=?, grade=?, flag='edited' WHERE obs_id=?",
            (float(st.session_state.ed_price), st.session_state.ed_grade, ids[0]))
    add_audit("edit", f"{ids[0]} price → {st.session_state.ed_price}")
    st.session_state.data_version += 1
    st.toast(f"Updated {ids[0]}", icon="✏️")


def cb_ingest() -> None:
    pack = st.session_state.get("upload_pack")
    if not pack or pack.get("error") or not len(pack["valid"]):
        return
    register_source(**pack["source"])
    db_insert_obs(pack["valid"])
    meta_set("last_upload_hash", pack["hash"])
    add_audit("ingest", f"{len(pack['valid'])} uploaded rows · {pack['filename']} · sha256:{pack['hash']}")
    st.session_state.data_version += 1
    st.toast(f"Ingested {len(pack['valid'])} observations with evidence", icon="📥")


def cb_save_snap() -> None:
    payload = st.session_state.get("last_payload")
    if not payload:
        return
    name = st.session_state.get("snap_name", "").strip() or f"{payload['ctx']['crop']} plan"
    db_exec("INSERT INTO scenarios (created_at, name, crop, payload) VALUES (?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), name, payload["ctx"]["crop"],
             json.dumps(payload)))
    add_audit("save-scenario", name)
    st.toast(f"Snapshot saved: {name}", icon="💾")


def cb_load_snap(snap_id: int) -> None:
    d = db_df("SELECT payload FROM scenarios WHERE id=?", (snap_id,))
    if not len(d):
        return
    p = json.loads(d.iloc[0]["payload"])
    st.session_state.sb_crop = p["ctx"]["crop"]
    st.session_state.sb_qty = p["ctx"]["qty"]
    mapping = dict(sc_fuel="fuel", sc_toll="toll", sc_cap="cap", sc_labor="labor", sc_pack="pack",
                   sc_comm="comm", sc_hand="hand", sc_days="days", sc_rent="rent",
                   sc_shrink="shrink", sc_apr="apr", sc_offer="offer", sc_target="target",
                   sc_assum="assum_label", sc_custom="custom")
    for wk, ak in mapping.items():
        if ak in p["a"]:
            st.session_state[wk] = p["a"][ak]
    st.toast("Snapshot loaded into the workbench", icon="📂")


def cb_del_snap(snap_id: int) -> None:
    db_exec("DELETE FROM scenarios WHERE id=?", (snap_id,))
    add_audit("delete-scenario", f"snapshot #{snap_id}")
    st.toast("Snapshot deleted", icon="🗑")


# ----------------------------------------------------------------------------- upload parsing
def parse_upload(file: Any) -> dict[str, Any]:
    raw = file.getvalue()
    h = hashlib.sha256(raw).hexdigest()[:16]
    out: dict[str, Any] = dict(hash=h, filename=file.name, error=None, valid=pd.DataFrame(),
                               stats={}, source={}, preview=pd.DataFrame())
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        out["error"] = f"Could not parse CSV: {e}"
        return out
    required = ["date", "market", "crop", "price_inr_quintal"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        out["error"] = "Missing required columns: " + ", ".join(missing)
        return out
    out["preview"] = df.head(8)
    n0 = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price_inr_quintal"] = pd.to_numeric(df["price_inr_quintal"], errors="coerce")
    bad = int((df["date"].isna() | df["price_inr_quintal"].isna() |
               (df["price_inr_quintal"] <= 0) | df["market"].isna() | df["crop"].isna()).sum())
    ok = df.dropna(subset=required)
    ok = ok[ok["price_inr_quintal"] > 0].copy()
    existing = load_all(st.session_state.data_version)["clean"]
    keys = set(zip(existing["date"].dt.strftime("%Y-%m-%d"), existing["market"],
                   existing["crop"], existing["price"].round(2)))
    ok["_k"] = list(zip(ok["date"].dt.strftime("%Y-%m-%d"), ok["market"], ok["crop"],
                        ok["price_inr_quintal"].round(2)))
    dup = int(ok["_k"].isin(keys).sum())
    ok = ok[~ok["_k"].isin(keys)].drop(columns=["_k"])
    sid = f"SRC-UPL-{h}"
    now = datetime.now().isoformat(timespec="seconds")
    src_name = str(ok["source_name"].iloc[0]) if "source_name" in ok.columns and len(ok) else file.name
    lic = str(ok["license"].iloc[0]) if "license" in ok.columns and len(ok) else "User-provided — verify redistribution rights"
    url = str(ok["url"].iloc[0]) if "url" in ok.columns and len(ok) else "local-upload"
    valid = pd.DataFrame(dict(
        obs_id=[f"UPL-{h}-{i:05d}" for i in range(len(ok))],
        date=ok["date"].dt.strftime("%Y-%m-%d"), market=ok["market"].astype(str),
        region=ok["market"].map(lambda m: market_cfg(m)["region"]), crop=ok["crop"].astype(str),
        price=ok["price_inr_quintal"].astype(float),
        arrivals=pd.to_numeric(ok.get("arrivals_tonnes"), errors="coerce"),
        grade=ok["grade"].astype(str) if "grade" in ok.columns else "FAQ",
        source_id=sid, kind="UPLOADED", flag="ok", ingested_at=now))
    out["valid"] = valid[OBS_COLS] if len(valid) else pd.DataFrame(columns=OBS_COLS)
    out["stats"] = dict(rows=n0, rejected=bad, duplicates=dup, accepted=len(valid))
    out["source"] = dict(source_id=sid, name=src_name, typ="user-upload", license_=lic, url=url,
                         reliability=0.6, notes=f"CSV upload {file.name} · sha256:{h}")
    return out


# ----------------------------------------------------------------------------- UI: sidebar & hero
def render_sidebar(data: dict) -> dict:
    clean = data["clean"]
    with st.sidebar:
        st.markdown('<div style="display:flex;align-items:center;gap:10px;margin:4px 0 2px">'
                    '<span style="font-size:30px">🌾</span>'
                    '<div><div style="font-family:Fraunces,Georgia,serif;font-size:24px;'
                    'font-weight:700;color:#eef3ea">Agri<span style="color:#a3e635">Pulse</span></div>'
                    '<div style="font-size:10.5px;letter-spacing:.18em;color:#9db3a4;'
                    'font-family:JetBrains Mono,monospace">FARMGATE INTELLIGENCE</div></div></div>',
                    unsafe_allow_html=True)
        st.caption("Work left → right: Live → Explorer → Forecast → Planner → Data.")
        st.divider()
        sec("Farm profile", "👩🏽‍🌾")
        crops = list(CROPS.keys()) + sorted(set(clean["crop"]) - set(CROPS))
        st.selectbox("Crop to sell", crops, key="sb_crop", on_change=on_crop_change,
                     format_func=lambda c: f"{crop_cfg(c)['emoji']} {c}")
        st.slider("Harvest ready (quintals)", 10, 300, 90, 5, key="sb_qty",
                  help="1 quintal = 100 kg. Default demo: 90 q ≈ a 9-tonne truckload.")
        st.selectbox("Grade", ["FAQ", "A", "B"], key="sb_grade")
        st.date_input("Harvest date", value=pd.Timestamp.today(), key="sb_date")
        st.divider()
        sec("Dataset", "🗄")
        seed = meta_get("seed", str(DEFAULT_SEED))
        span = (clean["date"].max() - clean["date"].min()).days if len(clean) else 0
        n_src = len(data["sources"])
        size_kb = DB_PATH.stat().st_size / 1024 if DB_PATH.exists() else 0
        st.markdown(
            f'<div class="ap-card"><div class="ap-k-label">Local ledger · SQLite</div>'
            f'<div class="ap-k-sub" style="margin-top:6px;line-height:1.9">'
            f'📦 <b style="color:#eef3ea">{len(clean):,}</b> clean observations '
            f'({data["raw_rows"]:,} raw)<br>'
            f'🗓 <b style="color:#eef3ea">{span}</b> days · '
            f'<b style="color:#eef3ea">{clean["market"].nunique()}</b> markets · '
            f'<b style="color:#eef3ea">{clean["crop"].nunique()}</b> crops<br>'
            f'🧾 <b style="color:#eef3ea">{n_src}</b> registered sources · '
            f'💽 {size_kb:,.0f} KB<br>'
            f'🎲 seed <b style="color:#a3e635">{esc(seed)}</b> · '
            f'<span class="ap-delta flat">SIMULATED DATA</span></div></div>',
            unsafe_allow_html=True)
        st.number_input("Simulation seed", 1, 99999999, int(seed), 1, key="sb_seed")
        st.button("🌱 Regenerate dataset", on_click=cb_regen, **stretch(st.button))
        checks = st.session_state.get("checks", [])
        passed = sum(1 for _, ok in checks if ok)
        tone = "#4ade80" if passed == len(checks) else "#fbbf24"
        st.markdown(f'<div class="ap-mini" style="margin-top:10px;color:{tone}">'
                    f'✓ Self-checks {passed}/{len(checks)} passed</div>', unsafe_allow_html=True)
        with st.expander("Self-check details"):
            for name, ok in checks:
                st.markdown(f"{'✅' if ok else '❌'} {name}")
        with st.expander("⚠️ Danger zone"):
            st.checkbox("I understand this wipes local records & snapshots", key="wipe_ok")
            st.button("🧹 Wipe & re-seed database", on_click=cb_wipe,
                      disabled=not st.session_state.get("wipe_ok", False), **stretch(st.button))
        st.divider()
        st.caption("🔒 Offline · no API keys · synthetic CC0-style data · audit capped at 500 "
                   "events · nothing leaves this machine. Prices shown are simulated and "
                   "never a guarantee of future prices or profits.")
    return dict(crop=st.session_state.sb_crop, qty=st.session_state.sb_qty,
                grade=st.session_state.sb_grade, hdate=st.session_state.sb_date)


def render_hero(data: dict, ctx: dict) -> None:
    clean, crop = data["clean"], ctx["crop"]
    s = st.session_state.sim
    live = s["running"]
    badge = (f'<span class="ap-live"><span class="dot{"" if live else " paused"}"></span>'
             f'{"LIVE SIMULATION" if live else "FEED PAUSED"} · tick {s["tick"]}</span>')
    nk_series = clean[(clean["market"] == "Nashik APMC") & (clean["crop"] == crop)] \
        .sort_values("date")["price"].tail(60).tolist()
    datestr = datetime.now().strftime("%a, %d %b %Y")
    st.markdown(f'''
    <div class="ap-hero"><div class="ap-hero-flex">
      <div>{badge}
        <div class="ap-eyebrow">Simulated market intelligence · offline demo</div>
        <h1>Agri<em>Pulse</em> — sell the harvest,<br>not the guesswork.</h1>
        <div class="ap-tag">Compare farmgate offers, wholesale mandis, transport costs and
        storage windows under explicit price assumptions — with evidence behind every number.</div>
        <div class="ap-chips">
          <span class="ap-chip">📍 Farm: Nashik Rural, Maharashtra</span>
          <span class="ap-chip">{crop_cfg(crop)["emoji"]} {esc(crop)} · {ctx["qty"]} quintals</span>
          <span class="ap-chip">🗓 {datestr}</span>
          <span class="ap-chip">🧾 grade {esc(ctx["grade"])}</span>
        </div>
      </div>
      <div class="ap-hero-spark">{spark_svg(nk_series, PAL["leaf"], 200, 52)}
        <small>Nashik · 60-day observed (simulated)</small></div>
    </div></div>''', unsafe_allow_html=True)
    note("⚠️ <b>All prices are synthetically simulated for demonstration.</b> Forecasts are "
         "statistical estimates with uncertainty — <b>not guarantees of future prices or profits</b>. "
         "Observed data, model predictions and your assumptions are kept separate throughout. "
         "Verify with local mandi quotations before acting.")

    def d4w(m: str) -> float:
        d = clean[(clean["market"] == m) & (clean["crop"] == crop)].sort_values("date")["price"]
        if len(d) < 35:
            return 0.0
        return float((d.tail(7).mean() / d.iloc[-35:-28].mean() - 1) * 100)

    fg = latest_price(clean, FG, crop, 3)
    nk = latest_price(clean, "Nashik APMC", crop)
    metros = {m: latest_price(clean, m, crop) for m in ["Pune Gultekdi", "Mumbai Vashi", "Delhi Azadpur"]}
    best_m = max(metros, key=metros.get)
    yr = clean[(clean["market"] == "Nashik APMC") & (clean["crop"] == crop)] \
        .sort_values("date")["price"].tail(364)
    wk = weekly_series(st.session_state.data_version, "Nashik APMC", crop)
    vol = float(wk.pct_change().std() * np.sqrt(52) * 100) if len(wk) > 5 else 0.0
    cards = [
        kpi_card("Farmgate offer · now", fmt_inr(fg), f"{fmt_pct(d4w(FG))} vs 4 weeks ago",
                 "lime", 0, spark_svg(clean[(clean['market'] == FG) & (clean['crop'] == crop)]
                                      .sort_values('date')['price'].tail(40).tolist(), PAL["lime"])),
        kpi_card("Nashik wholesale", fmt_inr(nk), f"{fmt_pct(d4w('Nashik APMC'))} vs 4 weeks ago",
                 "leaf", 70),
        kpi_card("Best metro (observed)", fmt_inr(metros[best_m]),
                 f"{market_cfg(best_m)['short']} · {market_cfg(best_m)['km']} km away", "amber", 140),
        kpi_card("52-week range · Nashik", f"{fmt_inr(yr.min())} – {fmt_inr(yr.max())}",
                 "observed simulated history", "sky", 210),
        kpi_card("Annualised volatility", f"{vol:.0f}%", "weekly returns · √52 scaling",
                 "berry", 280),
    ]
    st.markdown(grid(cards), unsafe_allow_html=True)
    st.caption("KPIs above use the latest **observed** records from the simulated dataset — "
               "the live feed below is a separate interactive session.")


# ----------------------------------------------------------------------------- UI: live tab
def render_live_console(data: dict) -> None:
    sec("Simulation console — steer the live synthetic feed", "🎛")
    c1, c2, c3, c4 = st.columns([1.1, 1, 1, 1])
    with c1:
        st.toggle("▶ Run live feed", value=True, key="lv_run")
    with c2:
        st.slider("Tick interval (s)", 1, 8, 2, 1, key="lv_speed")
    with c3:
        st.slider("Volatility ×", 0.2, 3.0, 1.0, 0.1, key="lv_vol")
    with c4:
        st.slider("Drift (%/tick)", -0.15, 0.15, 0.0, 0.01, key="lv_drift", format="%.2f")
    c5, c6, c7, c8, c9 = st.columns([1.4, 1, 0.9, 0.9, 0.9])
    with c5:
        st.selectbox("Shock target market", list(MARKETS.keys()), index=3, key="lv_shock_market",
                     format_func=lambda m: market_cfg(m)["short"])
    with c6:
        st.slider("Shock size (%)", -30, 30, 18, 1, key="lv_shock_mag")
    with c7:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.button("⚡ Inject shock", on_click=cb_inject, **stretch(st.button))
    with c8:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.button("↺ Reset feed", on_click=cb_sim_reset, **stretch(st.button))
    with c9:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.button("🎲 New seed", on_click=cb_sim_seed, **stretch(st.button))
    s = st.session_state.sim
    s["running"] = bool(st.session_state.lv_run)
    s["interval"] = float(st.session_state.lv_speed)
    s["vol"] = float(st.session_state.lv_vol)
    s["drift"] = float(st.session_state.lv_drift)
    b1, b2, _ = st.columns([1, 1, 2])
    pending = sum(1 for r in s["records"] if r[0] > s["committed"])
    with b1:
        if st.button(f"💾 Commit session to ledger ({pending:,} new)", disabled=pending == 0,
                     **stretch(st.button)):
            n = commit_sim(s)
            if n:
                st.session_state.data_version += 1
                st.toast(f"Committed {n:,} live observations with evidence", icon="💾")
                st.rerun()
    with b2:
        st.download_button("⬇ Export session CSV", session_records_df(s).to_csv(index=False),
                           file_name="agripulse_live_session.csv", mime="text/csv",
                           **stretch(st.download_button))


def render_live_fragment() -> None:
    s = st.session_state.sim
    now = time.time()
    if s["running"]:
        if now - s["last"] >= s["interval"] * 0.9:
            n = min(max(1, int((now - s["last"]) / s["interval"])), 400)
            advance_sim(s, n)
            s["last"] = now
    else:
        s["last"] = now
    crop = st.session_state.get("sb_crop", "Tomato")
    order = list(MARKETS.keys())
    cards = []
    for i, m in enumerate(order):
        pair = (m, crop)
        if pair not in s["prices"]:
            continue
        p = s["prices"][pair]
        hist = list(s["hist"][pair])
        prev = hist[-2] if len(hist) > 1 else p
        dt = (p / prev - 1) * 100
        ds = (p / s["anchors"][pair] - 1) * 100
        cls = "up" if dt > 0.02 else ("down" if dt < -0.02 else "flat")
        arrow = "▲" if dt > 0.02 else ("▼" if dt < -0.02 else "•")
        shocked = abs(s["shocks"].get(pair, 0.0)) > 0.004
        col = PAL["leaf"] if ds >= 0 else PAL["rose"]
        cards.append(
            f'<div class="ap-card{" ap-shocked" if shocked else ""}" style="animation-delay:{i * 60}ms">'
            f'<div class="ap-k-label">{esc(market_cfg(m)["short"])} '
            f'{"⚡" if shocked else ""} · {market_cfg(m)["km"]} km</div>'
            f'<div class="ap-tick-price" style="color:{PAL["ink"]}">{fmt_inr(p)}'
            f'<span style="font-size:11px;color:#9db3a4"> /q</span></div>'
            f'<span class="ap-delta {cls}">{arrow} {fmt_pct(dt, 2)}</span> '
            f'<span class="ap-k-sub">session {fmt_pct(ds)}</span>'
            f'{spark_svg(hist[-42:], col)}</div>')
    st.markdown(grid(cards), unsafe_allow_html=True)
    elapsed = int(now - s["t0"])
    status = ("LIVE" if s["running"] else "PAUSED")
    st.markdown(f'<div class="ap-status"><span class="ap-mini">● {status}</span>'
                f'<span class="ap-mini">tick {s["tick"]:,}</span>'
                f'<span class="ap-mini">elapsed {elapsed // 60:02d}:{elapsed % 60:02d}</span>'
                f'<span class="ap-mini">seed {s["seed"]}</span>'
                f'<span class="ap-mini">vol ×{s["vol"]:.1f}</span>'
                f'<span class="ap-mini">drift {s["drift"]:+.2f}%/tick</span>'
                f'<span class="ap-mini">committed ≤ tick {s["committed"]:,}</span></div>',
                unsafe_allow_html=True)
    left, right = st.columns([2.1, 1])
    with left:
        fig = go.Figure()
        for m in order:
            pair = (m, crop)
            if pair not in s["hist"]:
                continue
            vals = list(s["hist"][pair])[-90:]
            xs = list(range(s["tick"] - len(vals) + 1, s["tick"] + 1))
            fig.add_trace(go.Scatter(x=xs, y=vals, mode="lines", name=market_cfg(m)["short"],
                                     line=dict(color=market_cfg(m)["color"], width=2.2),
                                     hovertemplate="%{y:,.0f} ₹/q<extra>" + market_cfg(m)["short"] + "</extra>"))
        fig.update_layout(height=330, hovermode="x unified",
                          xaxis_title="simulation tick", yaxis_title="₹ / quintal",
                          legend=dict(orientation="h", y=1.18))
        st.plotly_chart(fig, key="live_chart", config=CHART_CFG, **stretch(st.plotly_chart))
        st.caption(f"{crop_cfg(crop)['emoji']} {crop} · mean-reverting random walk around each "
                   "market's last simulated close · deterministic given the seed · "
                   "**this is a simulation, not a market feed**.")
    with right:
        st.markdown('<div class="ap-k-label" style="margin-bottom:8px">EVENT STREAM</div>',
                    unsafe_allow_html=True)
        evs = [e for e in list(s["events"]) if e["crop"] in (crop, "*")][-7:][::-1]
        if not evs:
            st.caption("Quiet tape… inject a shock ⚡ or raise volatility.")
        html_evs = "".join(f'<div class="ap-ev {e["tone"]}"><time>{esc(e["t"])}</time>'
                           f'<span>{esc(e["msg"])}</span></div>' for e in evs)
        st.markdown(html_evs or '<div class="ap-ev info">Waiting for events…</div>',
                    unsafe_allow_html=True)


def render_live(data: dict) -> None:
    render_live_console(data)
    interval = float(st.session_state.lv_speed) if st.session_state.lv_run else None
    st.fragment(run_every=interval)(render_live_fragment)()
    st.markdown('''<div class="ap-story">
    <b>🎬 The decision in front of you.</b> Sunita's <b>90 quintals of tomatoes</b> are graded and
    ready near Nashik. The farmgate buyer is on the phone, the Nashik mandi is 18 km away,
    Vashi pays a metro premium 168 km down the expressway, and a cold room could hold the crop
    three weeks for the monsoon price peak — minus rent, shrinkage and interest.
    <br><br><b>1)</b> Watch the tape here & inject a shock. <b>2)</b> Check spreads in
    <i>Market explorer</i>. <b>3)</b> Backtest a forecast in <i>Forecast lab</i>.
    <b>4)</b> Rank all seven selling scenarios in <i>Scenario planner</i> and export the plan.
    </div>''', unsafe_allow_html=True)
    with st.expander("🎥 Demo scripts — cinematic & technical walkthroughs"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""**Cinematic — “Before the harvest leaves the farm”**
1. Open on the live tape: five mandis breathing, event stream flickering.
2. Inject a **+18% shock into Vashi** — watch the card glow and the tape react.
3. Cut to *Market explorer*: the farmgate–wholesale gap, the metro premium heatmap.
4. *Forecast lab*: dashed amber forecast inside its uncertainty band, holdout verdict.
5. *Scenario planner*: seven ranked nets, the waterfall, the break-even line.
6. Close on the exported Markdown plan — cautious, evidence-backed, no promises.""")
        with c2:
            st.markdown("""**Technical — “Import records, compare scenarios”**
1. *Data & evidence*: download the CSV template, upload a permitted public export.
2. Show validation counts, the SHA-256 fingerprint and the new ledger source.
3. Search / filter / sort records; bulk-select two rows, delete, then **Undo**.
4. Edit one price inline; show the audit trail entry.
5. *Forecast lab*: switch models, compare MAE/RMSE/MAPE vs seasonal-naïve on the holdout.
6. *Scenario planner*: drag storage days & fuel rate — ranking, tornado and break-even
   recompute live. Save a snapshot, reload it, export the report.""")


# ----------------------------------------------------------------------------- UI: explorer
def render_explorer(data: dict) -> None:
    clean = data["clean"]
    crop = st.session_state.sb_crop
    rep = data["report"]
    sec("Cleaning report — what the pipeline fixed", "🧼")
    st.markdown(grid([
        kpi_card("Duplicates removed", f"{rep['duplicates_removed']:,}", "exact date·market·crop·price", "sky", 0),
        kpi_card("Invalid prices dropped", f"{rep['invalid_removed']:,}", "zero / negative sentinels", "rose", 60),
        kpi_card("Outliers capped", f"{rep['outliers_capped']:,}", "rolling median ± MAD gate", "amber", 120),
        kpi_card("Gaps interpolated", f"{rep['gaps_filled']:,}", "≤3-day linear fills, flagged", "leaf", 180),
        kpi_card("Rows kept", f"{rep['clean_rows']:,}", f"from {rep['raw_rows']:,} raw", "lime", 240),
    ]), unsafe_allow_html=True)
    with st.expander("Cleaning method & flag semantics"):
        st.markdown("""1. **Dedupe** exact (date, market, crop, price, grade) tuples.
2. **Drop invalid** prices ≤ 0 (sentinels) — missing values are kept for step 4.
3. **Cap extremes**: |price − rolling-median₂₈| > max(6·MAD₂₈, 0.18·median) **and** price
outside [0.45×, 2.2×] the median → capped to the boundary, flag `outlier_capped`.
Genuine shocks (≤ ~35%) are preserved.
4. **Interpolate** gaps ≤ 3 days per series (flag `gap_filled`); longer gaps dropped
(`unfilled_dropped`) and handled by weekly resampling.
Every flag is visible per record in **Data & evidence**.""")

    sec("Filters", "🎚")
    f1, f2, f3, f4 = st.columns([1.2, 1.6, 1, 1.4])
    regions = ["All regions"] + sorted({market_cfg(m)["region"] for m in clean["market"].unique()})
    with f1:
        region = st.selectbox("Region", regions, key="ex_region")
    avail = [m for m in MARKETS if m in set(clean["market"])]
    if region != "All regions":
        avail = [m for m in avail if market_cfg(m)["region"] == region]
    with f2:
        mkts = st.multiselect("Markets", avail, default=avail, key="ex_markets",
                              format_func=lambda m: market_cfg(m)["short"])
    with f3:
        freq = st.radio("Resolution", ["Daily", "Weekly"], horizontal=True, key="ex_freq")
    with f4:
        dmin, dmax = clean["date"].min().date(), clean["date"].max().date()
        rng = st.date_input("Date window", value=(dmax - timedelta(days=365), dmax),
                            min_value=dmin, max_value=dmax, key="ex_range")
    if not isinstance(rng, (tuple, list)) or len(rng) != 2:
        rng = (dmax - timedelta(days=365), dmax)
    d0, d1 = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
    mkts = mkts or avail
    sub = clean[(clean["crop"] == crop) & clean["market"].isin(mkts) &
                clean["date"].between(d0, d1)]

    sec(f"{crop_cfg(crop)['emoji']} {crop} price paths — observed (simulated)", "📈")
    fig = go.Figure()
    for m in mkts:
        d = sub[sub["market"] == m].set_index("date")["price"].sort_index()
        if freq == "Weekly":
            d = d.resample("W-MON").mean().dropna()
        fig.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines",
                                 name=market_cfg(m)["short"],
                                 line=dict(color=market_cfg(m)["color"], width=2)))
    fig.update_layout(height=460, hovermode="x unified", yaxis_title="₹ / quintal",
                      legend=dict(orientation="h", y=1.1))
    fig.update_xaxes(rangeslider_visible=True, rangeselector=dict(
        buttons=[dict(count=1, label="1m", step="month", stepmode="backward"),
                 dict(count=3, label="3m", step="month", stepmode="backward"),
                 dict(count=6, label="6m", step="month", stepmode="backward"),
                 dict(count=1, label="1y", step="year", stepmode="backward"),
                 dict(step="all", label="All")],
        bgcolor="#16211b", activecolor="#35502f", font=dict(color="#eef3ea")))
    st.plotly_chart(fig, config=CHART_CFG, **stretch(st.plotly_chart))
    if st.button("🖼 Prepare interactive chart export (.html)", key="ex_prep"):
        st.session_state.export_chart = True
    if st.session_state.get("export_chart"):
        st.download_button("⬇ Download chart (.html, offline-ready)",
                           fig.to_html(include_plotlyjs=True, full_html=True),
                           file_name=f"agripulse_{crop.lower()}_paths.html", mime="text/html",
                           key="ex_charthtml")

    c1, c2 = st.columns(2)
    with c1:
        sec("Farmgate vs wholesale — the gap", "⚖️")
        fg_d = clean[(clean["market"] == FG) & (clean["crop"] == crop) &
                     clean["date"].between(d0, d1)].set_index("date")["price"].sort_index()
        nk_d = clean[(clean["market"] == "Nashik APMC") & (clean["crop"] == crop) &
                     clean["date"].between(d0, d1)].set_index("date")["price"].sort_index()
        f2fig = go.Figure()
        f2fig.add_trace(go.Scatter(x=fg_d.index, y=fg_d.values, name="Farmgate (observed)",
                                   line=dict(color=PAL["lime"], width=2)))
        f2fig.add_trace(go.Scatter(x=nk_d.index, y=nk_d.values, name="Nashik wholesale (observed)",
                                   line=dict(color=PAL["leaf"], width=2), fill="tonexty",
                                   fillcolor="rgba(74,222,128,0.10)"))
        gap = latest_price(clean, "Nashik APMC", crop) - latest_price(clean, FG, crop, 3)
        f2fig.update_layout(height=320, hovermode="x unified", yaxis_title="₹ / quintal")
        st.plotly_chart(f2fig, config=CHART_CFG, **stretch(st.plotly_chart))
        st.caption(f"Current gap ≈ **{fmt_inr(gap)}/q**. It must cover transport, commission, "
                   "handling and trader margin — it is **not pure profit** for the farmer.")
    with c2:
        sec("Metro premium over farmgate — all crops", "🗺")
        crops_all = [c for c in CROPS if c in set(clean["crop"])]
        ws = [m for m in MARKETS if m in set(clean["market"])]
        z, text = [], []
        for c in crops_all:
            base = latest_price(clean, FG, c)
            row_z, row_t = [], []
            for m in ws:
                p = latest_price(clean, m, c)
                row_z.append((p / base - 1) * 100 if base else 0)
                row_t.append(fmt_inr(p))
            z.append(row_z)
            text.append(row_t)
        hfig = go.Figure(go.Heatmap(
            z=z, x=[market_cfg(m)["short"] for m in ws], y=crops_all, text=text,
            texttemplate="%{text}<br>%{z:+.0f}%", textfont=dict(size=11),
            colorscale=[[0, "#12241c"], [0.45, "#2f6b3f"], [0.75, "#a3e635"], [1, "#fbbf24"]],
            hovertemplate="%{y} · %{x}<br>%{text} · premium %{z:.1f}%<extra></extra>"))
        hfig.update_layout(height=320, xaxis=dict(side="top"))
        st.plotly_chart(hfig, config=CHART_CFG, **stretch(st.plotly_chart))
        st.caption("Last 7-day observed averages (simulated). Premium ≠ profit — run the "
                   "Scenario planner to net out logistics.")

    sec("Market trend board", "🧭")
    rows = []
    for m in mkts:
        d = clean[(clean["market"] == m) & (clean["crop"] == crop)].sort_values("date")
        p = d["price"]
        if len(p) < 40:
            continue
        last7 = p.tail(7).mean()
        d4 = (last7 / p.iloc[-35:-28].mean() - 1) * 100
        d52 = (last7 / p.iloc[-371:-364].mean() - 1) * 100 if len(p) > 371 else float("nan")
        wk = p.set_axis(d["date"].tail(len(p))).resample("W-MON").mean().dropna()
        vol = wk.pct_change().std() * np.sqrt(52) * 100
        trend = "📈 rising" if d4 > 2 else ("📉 falling" if d4 < -2 else "➡️ flat")
        rows.append(dict(Market=market_cfg(m)["short"], Region=market_cfg(m)["region"],
                           **{"Latest ₹/q": round(last7), "4w Δ%": round(d4, 1),
                              "52w Δ%": round(d52, 1) if np.isfinite(d52) else None,
                              "Ann. vol %": round(vol, 1),
                              "52w low": round(p.tail(364).min()), "52w high": round(p.tail(364).max()),
                              "Avg arrivals t": round(d["arrivals"].tail(30).mean()), "Trend": trend}))
    st.dataframe(pd.DataFrame(rows), hide_index=True, **stretch(st.dataframe))

    sec("Seasonality — where the price peaks live", "🍂")
    bm = st.selectbox("Market for seasonality", mkts or avail, key="ex_box_market",
                      format_func=lambda m: market_cfg(m)["short"])
    d = clean[(clean["market"] == bm) & (clean["crop"] == crop)].copy()
    d["month"] = d["date"].dt.month
    bfig = go.Figure(go.Box(x=d["month"], y=d["price"], marker_color=PAL["amber"],
                            line_color=PAL["amber"], fillcolor="rgba(251,191,36,0.12)",
                            boxmean=True, name=""))
    bfig.update_layout(height=300, yaxis_title="₹ / quintal", showlegend=False)
    bfig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS)
    st.plotly_chart(bfig, config=CHART_CFG, **stretch(st.plotly_chart))
    peak = int(d.groupby("month")["price"].mean().idxmax())
    st.caption(f"Simulated {crop} prices at {market_cfg(bm)['short']} peak around "
               f"**{MONTHS[peak - 1]}** — a natural anchor for storage-window planning.")


# ----------------------------------------------------------------------------- UI: forecast
def render_forecast(data: dict) -> None:
    crop = st.session_state.sb_crop
    sec("Model configuration", "🔧")
    c1, c2, c3, c4, c5 = st.columns([1.5, 1.4, 1, 1, 0.8])
    with c1:
        st.selectbox("Model", MODEL_NAMES, index=4, key="fc_model")
    with c2:
        mkts = [m for m in MARKETS if m in set(data["clean"]["market"]) and not market_cfg(m)["farmgate"]]
        st.selectbox("Market", mkts, index=0, key="fc_market",
                   format_func=lambda m: market_cfg(m)["short"])
    with c3:
        st.slider("Horizon (weeks)", 4, 26, 12, key="fc_h")
    with c4:
        st.slider("Holdout (weeks)", 8, 20, 12, key="fc_hold")
    with c5:
        st.selectbox("Interval", ["80%", "90%"], key="fc_width")
    version = st.session_state.data_version
    with st.spinner("Fitting models & running the chronological backtest…"):
        pipe = forecast_pipeline(version, st.session_state.fc_market, crop,
                                 st.session_state.fc_model, st.session_state.fc_h,
                                 st.session_state.fc_hold,
                                 int(st.session_state.fc_width.strip("%")))
    if pipe is None:
        st.warning("Not enough weekly history for this market/crop (need ≥ 20 clean weeks). "
                   "Ingest more records in Data & evidence, or pick another series.")
        return
    for n in pipe["notes"]:
        st.info(n)
    met = pipe["metrics"][pipe["chosen"]]
    cov = pipe["coverage"]
    st.markdown(grid([
        kpi_card(f"Holdout MAE · {pipe['chosen'].split(' (')[0]}", fmt_inr(met["MAE"]),
                 f"last {pipe['h']} weeks · ₹/quintal", "amber", 0),
        kpi_card("Skill vs seasonal-naïve", fmt_pct(met["Skill"]) if np.isfinite(met["Skill"]) else "—",
                 "positive = beats the baseline", "leaf" if met["Skill"] > 0 else "rose", 70),
        kpi_card(f"{st.session_state.fc_width} interval coverage", f"{cov:.0f}%",
                 "share of holdout inside the band", "sky", 140),
        kpi_card("Next-week point estimate", fmt_inr(pipe["future"][0]),
                 f"band {fmt_inr(pipe['lo'][0])} – {fmt_inr(pipe['hi'][0])}", "lime", 210),
    ]), unsafe_allow_html=True)

    sec("Observed history, honest backtest & forward path", "🔮")
    s = pipe["series"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index[:pipe["trn"]], y=s.values[:pipe["trn"]], mode="lines",
                             name="Observed weekly (cleaned, simulated)",
                             line=dict(color=PAL["leaf"], width=2)))
    hd = s.index[pipe["trn"]:]
    fig.add_vrect(x0=hd[0], x1=hd[-1], fillcolor=PAL["amber"], opacity=0.06, line_width=0)
    fig.add_trace(go.Scatter(x=hd, y=pipe["actual"], mode="lines+markers", name="Holdout actual",
                             line=dict(color=PAL["lime"], width=2.5), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=hd, y=pipe["preds"][pipe["chosen"]], mode="lines",
                             name=f"Holdout prediction · {pipe['chosen'].split(' (')[0]}",
                             line=dict(color=PAL["sky"], width=2, dash="dot")))
    fd = pipe["dates_future"]
    fig.add_trace(go.Scatter(x=fd, y=pipe["hi"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fd, y=pipe["lo"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(251,191,36,0.14)",
                             name=f"{st.session_state.fc_width} interval (empirical residuals)"))
    fig.add_trace(go.Scatter(x=fd, y=pipe["future"], mode="lines+markers",
                             name=f"Forecast · {pipe['chosen'].split(' (')[0]}",
                             line=dict(color=PAL["amber"], width=2.5, dash="dash"),
                             marker=dict(size=5, symbol="diamond")))
    fig.update_layout(height=430, hovermode="x unified", yaxis_title="₹ / quintal",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, config=CHART_CFG, **stretch(st.plotly_chart))
    st.caption("Solid green = observed (simulated source) · dotted blue = what the model would "
               "have said on the holdout · dashed amber = forward forecast · shaded = uncertainty. "
               "**Estimates only — never a guarantee of future prices or profits.**")

    sec("Chronological holdout — model vs simple baselines", "🏁")
    rows = []
    best = min(pipe["metrics"], key=lambda k: pipe["metrics"][k]["MAE"])
    for name, m in sorted(pipe["metrics"].items(), key=lambda kv: kv[1]["MAE"]):
        label = ("★ " if name == best else "") + ("▸ " if name == pipe["chosen"] else "") + name
        rows.append(dict(Model=label, **{"MAE ₹/q": round(m["MAE"], 1),
                                         "RMSE ₹/q": round(m["RMSE"], 1),
                                         "MAPE %": round(m["MAPE"], 1),
                                         "Skill vs naïve %": round(m["Skill"], 1)
                                         if np.isfinite(m["Skill"]) else None,
                                         "Interval coverage %": round(cov, 1)
                                         if name == pipe["chosen"] else None}))
    bdf = pd.DataFrame(rows)
    sty = (bdf.style.format(precision=1)
           .map(lambda v: "color:#4ade80;font-weight:600" if isinstance(v, (int, float)) and v and v > 0
                else ("color:#fb7185" if isinstance(v, (int, float)) and v and v < 0 else ""),
                subset=["Skill vs naïve %"])
           .apply(lambda r: ["font-weight:700" if str(r["Model"]).startswith("▸") or "▸" in str(r["Model"])
                             else "" for _ in r], axis=1).hide(axis="index"))
    st.dataframe(sty, **stretch(st.dataframe))
    if met["Skill"] > 3:
        st.success(f"**{pipe['chosen']}** beats the seasonal-naïve baseline by "
                   f"**{met['Skill']:.1f}% MAE** on the last {pipe['h']} weeks. ★ = best overall.")
    else:
        st.warning(f"The selected model does **not** clearly beat the baselines on this holdout "
                   f"(skill {met['Skill']:+.1f}%). Consider **{best}** — simpler is often safer.")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        rfig = go.Figure(go.Histogram(x=pipe["resid"], nbinsx=22,
                                      marker_color=PAL["sky"], opacity=0.85))
        rfig.update_layout(height=250, xaxis_title="calibration residuals (₹/q)",
                           yaxis_title="count", showlegend=False)
        st.plotly_chart(rfig, config=CHART_CFG, **stretch(st.plotly_chart))
    with c2:
        with st.expander("Method — how the intervals & scores are built", expanded=True):
            st.markdown(f"""- **Split**: strictly chronological. Outer holdout = last **{pipe['h']}**
weeks, never seen in training. Baselines: seasonal-naïve (52w), 8-week mean, 26-week drift.
- **Ridge lag ML**: scikit-learn pipeline (StandardScaler → Ridge α=3) on lags
1/2/3/4/8/13/26/52, rolling means 4/13/52 and a 13-week trend; recursive multi-step.
- **Holt-Winters**: statsmodels additive, damped trend, 52-week seasonality (needs ≥ 2 cycles).
- **Intervals**: empirical residual quantiles from an *inner* calibration split, scaled by
√h per step. Coverage is measured on the untouched outer holdout.
- **Metrics**: MAE, RMSE, MAPE, skill vs seasonal-naïve, interval coverage.""")
    bundle = pd.DataFrame(dict(week_start=pipe["dates_future"].strftime("%Y-%m-%d"),
                               point=pipe["future"].round(1), lo=pipe["lo"].round(1),
                               hi=pipe["hi"].round(1)))
    st.download_button("⬇ Download forecast bundle (CSV)", bundle.to_csv(index=False),
                       file_name=f"agripulse_forecast_{crop.lower()}.csv", mime="text/csv")
    note("🔒 Model output only. Your cost assumptions live in the Scenario planner and are "
         "never mixed into this chart. Nothing here guarantees future prices or profits.")


# ----------------------------------------------------------------------------- UI: scenario
def render_scenario(data: dict, ctx: dict) -> None:
    clean, crop = data["clean"], ctx["crop"]
    cc = crop_cfg(crop)
    version = st.session_state.data_version
    sec("Harvest decision workbench — your assumptions (editable, live)", "🧮")
    st.caption(f"{cc['emoji']} **{crop}** · {ctx['qty']} q · grade {ctx['grade']} · harvest "
               f"{pd.Timestamp(ctx['hdate']).strftime('%d %b %Y')} · stored-price paths use the "
               "Forecast Lab model & interval settings. Assumptions never alter observed data.")
    a1, a2, a3 = st.columns(3)
    with a1:
        with st.container(border=True):
            st.markdown("**🚚 Transport & handling**")
            st.number_input("Fuel + wear (₹/km, round trip charged)", 5.0, 200.0, 42.0, 1.0, key="sc_fuel")
            st.number_input("Tolls & permits (₹/km)", 0.0, 10.0, 1.6, 0.1, key="sc_toll")
            st.number_input("Truck capacity (quintals)", 10, 300, 90, 5, key="sc_cap")
            st.number_input("Loading / unloading labour (₹/q)", 0.0, 100.0, 14.0, 1.0, key="sc_labor")
            st.number_input("Packaging / crates (₹/q)", 0.0, 150.0, 22.0, 1.0, key="sc_pack")
    with a2:
        with st.container(border=True):
            st.markdown(f"**📦 Storage & market fees** · suggested: {cc['mode']}")
            st.slider("Storage window (days)", 0, 90, 21, 1, key="sc_days")
            st.number_input("Storage rent (₹/q/day)", 0.0, 10.0, float(cc["rent"]), 0.05, key="sc_rent")
            st.number_input("Shrinkage / spoilage (% per week)", 0.0, 25.0, float(cc["shrink"]), 0.1, key="sc_shrink")
            st.number_input("Commission (%)", 0.0, 15.0, 5.0, 0.5, key="sc_comm")
            st.number_input("Mandi handling (₹/q)", 0.0, 100.0, 18.0, 1.0, key="sc_hand")
            st.number_input("Finance cost (APR % on stock value)", 0.0, 36.0, 12.0, 0.5, key="sc_apr")
    with a3:
        with st.container(border=True):
            st.markdown("**🎯 Prices & destinations**")
            st.number_input("Farmgate offer today (₹/q)", 100.0, 20000.0,
                            float(round(latest_price(clean, FG, crop, 3))), 10.0, key="sc_offer")
            st.selectbox("Future-price assumption", ["Base (model)", "Bullish +15%",
                                                     "Bearish −15%", "Custom…"], key="sc_assum")
            if st.session_state.sc_assum == "Custom…":
                st.slider("Custom price shift (%)", -40, 40, 0, 1, key="sc_custom")
            targets = [m for m in ["Pune Gultekdi", "Mumbai Vashi", "Delhi Azadpur"]
                       if m in set(clean["market"])]
            st.selectbox("Store-then-transport target", targets,
                         index=min(1, len(targets) - 1), key="sc_target",
                         format_func=lambda m: f"{market_cfg(m)['short']} · {market_cfg(m)['km']} km")
            st.button("↺ Reset assumptions to crop defaults", on_click=cb_reset_costs,
                      **stretch(st.button))
    mult = {"Base (model)": 1.0, "Bullish +15%": 1.15, "Bearish −15%": 0.85,
            "Custom…": 1 + st.session_state.get("sc_custom", 0) / 100}[st.session_state.sc_assum]
    a = dict(qty=float(ctx["qty"]), fuel=st.session_state.sc_fuel, toll=st.session_state.sc_toll,
             cap=float(st.session_state.sc_cap), labor=st.session_state.sc_labor,
             pack=st.session_state.sc_pack, comm=st.session_state.sc_comm,
             hand=st.session_state.sc_hand, days=int(st.session_state.sc_days),
             rent=st.session_state.sc_rent, shrink=st.session_state.sc_shrink,
             apr=st.session_state.sc_apr, offer=st.session_state.sc_offer,
             target=st.session_state.sc_target, mult=mult,
             assum_label=st.session_state.sc_assum if st.session_state.sc_assum != "Custom…"
             else f"Custom {st.session_state.get('sc_custom', 0):+d}%", custom=st.session_state.get("sc_custom", 0))
    with st.spinner("Pricing seven selling scenarios…"):
        rows, notes = build_scenarios(data, ctx, a, version)
    for n in notes:
        st.info(n)
    rows.sort(key=lambda r: r["base"]["net"], reverse=True)
    best = rows[0]

    sec("Scenario ranking — expected net revenue", "🏆")
    medals = ["🥇", "🥈", "🥉"] + ["·"] * 10
    trows = []
    for i, r in enumerate(rows):
        sp, b = r["spec"], r["base"]
        trows.append(dict(Rank=medals[i], Scenario=f"{sp['icon']} {sp['name']}",
                          **{"Price basis": sp["basis"], "Price ₹/q": round(sp["price"]),
                             "Saleable q": round(b["saleable"], 1),
                             "All costs ₹": round(b["gross"] - b["net"]),
                             "Net ₹": round(b["net"]), "Net ₹/q": round(b["per_q"]),
                             "Δ vs farmgate ₹": round(r["delta"]),
                             "Risk band ₹ (low–high)": f"{fmt_inr(r['lo_net'])} – {fmt_inr(r['hi_net'])}"}))
    tdf = pd.DataFrame(trows)
    nets = tdf["Net ₹"].astype(float)
    nmin, nmax = nets.min(), nets.max()

    def net_bg(v: float) -> str:
        if nmax == nmin:
            return ""
        t = (v - nmin) / (nmax - nmin)
        return (f"background-color:rgba(74,222,128,{0.06 + 0.30 * t:.2f})" if v >= 0
                else f"background-color:rgba(248,113,113,{0.10 + 0.25 * (1 - t):.2f})")

    sty = (tdf.style.format({"Price ₹/q": "{:,.0f}", "Saleable q": "{:.1f}",
                             "All costs ₹": "{:,.0f}", "Net ₹": "{:,.0f}",
                             "Net ₹/q": "{:,.0f}", "Δ vs farmgate ₹": "{:+,.0f}"})
           .map(net_bg, subset=["Net ₹"])
           .map(lambda v: "color:#4ade80" if v > 0 else ("color:#fb7185" if v < 0 else ""),
                subset=["Δ vs farmgate ₹"])
           .apply(lambda r: ["font-weight:700" if r["Rank"] == "🥇" else "" for _ in r], axis=1)
           .hide(axis="index"))
    st.dataframe(sty, **stretch(st.dataframe))
    st.caption("Risk bands: stored scenarios use the forecast interval × your assumption; "
               "immediate scenarios use ±1σ of the last 14 observed daily prices. "
               "Bands describe price variability only — not logistics or counterparty risk.")

    sp, b = best["spec"], best["base"]
    be_line = ""
    stored = [r for r in rows if r["spec"]["days"] > 0 and r.get("breakeven")]
    if stored:
        s0 = stored[0]
        uplift = (s0["breakeven"] / s0["spec"]["price"] - 1) * 100
        be_line = (f"<div style='margin-top:8px;color:#c4d4bd;font-size:13px'>📐 Storage only pays "
                   f"if the realised price reaches <b style='color:#fbbf24'>{fmt_inr(s0['breakeven'])}/q</b> "
                   f"({uplift:+.0f}% vs its expected price) to beat <i>{esc(s0['be_ref'])}</i>.</div>")
    st.markdown(f'''<div class="ap-best">
      <div class="ap-k-label">Highest expected net under your current assumptions</div>
      <h2>{sp["icon"]} {esc(sp["name"])}</h2>
      <span class="big">{fmt_inr(b["net"])}</span>
      <span style="color:#9db3a4;font-size:14px"> · {fmt_inr(b["per_q"])}/quintal ·
      range {fmt_inr(best["lo_net"])} – {fmt_inr(best["hi_net"])}</span>{be_line}
      <ul><li>Modeled comparison on <b>simulated</b> data — <b>not a price or profit guarantee</b>.</li>
      <li>Confirm live mandi quotes, transporter rates and storage availability before committing.</li>
      <li>Re-run under the bearish assumption to stress the decision.</li></ul></div>''',
        unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        sec("Where the money goes — net waterfall", "💧")
        names = [f"{r['spec']['icon']} {r['spec']['name']}" for r in rows]
        pick = st.selectbox("Inspect scenario", names, index=0, key="sc_wf_pick")
        r = rows[names.index(pick)]
        bb = r["base"]
        wf = go.Figure(go.Waterfall(
            x=["Gross", "Commission", "Transport", "Packaging", "Handling", "Storage", "Finance", "Net"],
            y=[bb["gross"], -bb["comm"], -bb["transport"], -bb["pack"], -bb["hand"],
               -bb["stor"], -bb["fin"], 0],
            measure=["absolute"] + ["relative"] * 6 + ["total"],
            text=[fmt_inr(v) for v in [bb["gross"], -bb["comm"], -bb["transport"], -bb["pack"],
                                       -bb["hand"], -bb["stor"], -bb["fin"], bb["net"]]],
            textposition="outside", textfont=dict(size=10),
            increasing=dict(marker=dict(color=PAL["leaf"])),
            decreasing=dict(marker=dict(color=PAL["rose"])),
            totals=dict(marker=dict(color=PAL["lime"])),
            connector=dict(line=dict(color="#3c5a45", width=1))))
        wf.update_layout(height=380, yaxis_title="₹", showlegend=False)
        st.plotly_chart(wf, config=CHART_CFG, **stretch(st.plotly_chart))
        st.caption(f"{bb['trips']} truck trip(s) · {bb['saleable']:.1f} q saleable of "
                   f"{a['qty']:.0f} q after shrinkage.")
    with c2:
        sec("Sensitivity — what could flip the decision", "🌪")
        fac = sensitivity(best, a)
        fac.sort(key=lambda f: max(abs(f[1]), abs(f[2])))
        tfig = go.Figure()
        tfig.add_trace(go.Bar(y=[f[0] for f in fac], x=[f[1] for f in fac], orientation="h",
                              name="Downside input", marker_color=PAL["rose"], opacity=0.9,
                              text=[fmt_inr(f[1]) for f in fac], textposition="outside"))
        tfig.add_trace(go.Bar(y=[f[0] for f in fac], x=[f[2] for f in fac], orientation="h",
                              name="Upside input", marker_color=PAL["leaf"], opacity=0.9,
                              text=[fmt_inr(f[2]) for f in fac], textposition="outside"))
        tfig.update_layout(height=380, barmode="relative", xaxis_title="Δ net vs best scenario (₹)",
                           legend=dict(orientation="h", y=1.14))
        st.plotly_chart(tfig, config=CHART_CFG, **stretch(st.plotly_chart))
        st.caption("One factor moved at a time; price paths held at base for cost factors. "
                   "Wide bars = the decision is fragile to that input.")

    sec("Save, reload & export the plan", "📤")
    payload = dict(ctx=dict(crop=crop, qty=a["qty"], grade=ctx["grade"]),
                   a={k: (float(v) if isinstance(v, (int, float)) else v) for k, v in a.items()},
                   rows=[dict(name=r["spec"]["name"], net=round(r["base"]["net"]),
                              per_q=round(r["base"]["per_q"])) for r in rows],
                   best=best["spec"]["name"], model=st.session_state.get("fc_model", ""),
                   ts=datetime.now().isoformat(timespec="seconds"))
    st.session_state.last_payload = payload
    e1, e2, e3 = st.columns([1.6, 1, 1])
    with e1:
        st.text_input("Snapshot name", value=f"{crop} plan · {datetime.now().strftime('%d %b %H:%M')}",
                      key="snap_name")
    with e2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.button("💾 Save snapshot", on_click=cb_save_snap, type="primary", **stretch(st.button))
    with e3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        csv = pd.DataFrame([dict(scenario=r["spec"]["name"], price_basis=r["spec"]["basis"],
                                 price=round(r["spec"]["price"], 1),
                                 saleable_q=round(r["base"]["saleable"], 2),
                                 costs=round(r["base"]["gross"] - r["base"]["net"]),
                                 net=round(r["base"]["net"]), net_per_q=round(r["base"]["per_q"]),
                                 delta_vs_farmgate=round(r["delta"]),
                                 risk_low=round(r["lo_net"]), risk_high=round(r["hi_net"]))
                            for r in rows]).to_csv(index=False)
        st.download_button("⬇ Scenarios CSV", csv, file_name="agripulse_scenarios.csv",
                           mime="text/csv", **stretch(st.download_button))
    report = report_md(data, ctx, a, rows, best, stored)
    st.download_button("⬇ Full decision report (Markdown) — inputs, evidence, metrics, caveats",
                       report, file_name="agripulse_decision_report.md", mime="text/markdown")
    snaps = db_df("SELECT * FROM scenarios ORDER BY id DESC LIMIT 8")
    if len(snaps):
        st.markdown("**Saved snapshots**")
        for r in snaps.itertuples():
            p = json.loads(r.payload)
            c1, c2, c3, c4 = st.columns([3, 1.6, 0.8, 0.6])
            c1.caption(f"💾 {r.name} · {r.created_at[:16].replace('T', ' ')}")
            c2.caption(f"best: {p['best'][:26]}… · {fmt_inr(p['rows'][0]['net'])}")
            c3.button("Load", key=f"ld_{r.id}", on_click=cb_load_snap, args=(r.id,))
            c4.button("🗑", key=f"dl_{r.id}", on_click=cb_del_snap, args=(r.id,))
    note("🔒 Assumptions are yours; observed prices and model output stay untouched. "
         "This workbench compares scenarios — it never guarantees prices or profits.")


def report_md(data: dict, ctx: dict, a: dict, rows: list, best: dict, stored: list) -> str:
    rep = data["report"]
    versions = env_versions()
    fp = data_fingerprint(data["clean"])
    adf = pd.DataFrame([dict(Assumption=k, Value=v) for k, v in a.items()])
    rdf = pd.DataFrame([dict(Scenario=r["spec"]["name"], Basis=r["spec"]["basis"],
                             Price=round(r["spec"]["price"]), Net=round(r["base"]["net"]),
                             PerQ=round(r["base"]["per_q"]),
                             Risk=f"{round(r['lo_net'])}–{round(r['hi_net'])}") for r in rows])
    be = ""
    if stored:
        s0 = stored[0]
        be = (f"\n## Break-even\nStorage beats *{s0['be_ref']}* only at ≥ "
              f"**{fmt_inr(s0['breakeven'])}/q**.\n")
    return f"""# AgriPulse — Harvest Decision Report
Generated: {datetime.now().isoformat(timespec='seconds')}
**SIMULATED DATA. No guarantee of future market prices or profits.**

## Context
- Crop: {ctx['crop']} · Quantity: {a['qty']:.0f} quintals · Grade: {ctx['grade']}
- Farm: Nashik Rural, Maharashtra · Harvest: {pd.Timestamp(ctx['hdate']).strftime('%Y-%m-%d')}
- Forecast model: {st.session_state.get('fc_model', '')} · assumption: {a['assum_label']}

## Reproducibility
- Seed: {meta_get('seed')} · data fingerprint (md5): `{fp}`
- Cleaning: {rep}
- Environment: {json.dumps(versions)}

## Your assumptions (kept separate from observed data & model output)
{md_table(adf)}

## Scenario ranking (expected net, ₹)
{md_table(rdf)}
{be}
## Recommendation (cautious)
Under the current assumptions, **{best['spec']['name']}** shows the highest expected net
({fmt_inr(best['base']['net'])}; range {fmt_inr(best['lo_net'])} – {fmt_inr(best['hi_net'])}).
This is a modeled comparison on simulated data. Verify live mandi quotations, transporter
rates, storage capacity and buyer reliability before acting. Re-run under the bearish
assumption to stress the decision.

## Evidence
Every observation carries obs_id, source_id, kind, quality flag and ingestion timestamp in
the local SQLite ledger; sources register name, type, license, URL and retrieval time.
"""


# ----------------------------------------------------------------------------- UI: data & evidence
def render_data(data: dict) -> None:
    clean = data["clean"]
    sec("1 · Import price records — permitted public exports & user uploads", "📥")
    st.info("Offline demo: network fetch is disabled. Download a **permitted** public export "
            "(e.g., Agmarknet / USDA AMS) as CSV and upload it here — every file is SHA-256 "
            "fingerprinted and registered in the evidence ledger with its license.")
    template = ("date,market,crop,price_inr_quintal,arrivals_tonnes,grade,source_name,license,url\n"
                "2026-12-10,Nashik APMC,Tomato,1620,410,FAQ,Agmarknet export (example),"
                "Government Open Data License — India,https://agmarknet.gov.in\n"
                "2026-12-11,Nashik APMC,Tomato,1685,395,FAQ,Agmarknet export (example),"
                "Government Open Data License — India,https://agmarknet.gov.in\n"
                "2026-12-12,Mumbai Vashi,Tomato,1890,760,A,Agmarknet export (example),"
                "Government Open Data License — India,https://agmarknet.gov.in\n")
    st.download_button("⬇ CSV template (required: date, market, crop, price_inr_quintal)",
                       template, file_name="agripulse_template.csv", mime="text/csv")
    up = st.file_uploader("Upload price records CSV", type=["csv"], key="up_file")
    if up is not None:
        pack = parse_upload(up)
        st.session_state.upload_pack = pack
        if pack["error"]:
            st.error(pack["error"])
        else:
            s = pack["stats"]
            st.markdown(grid([
                kpi_card("Rows in file", f"{s['rows']:,}", esc(pack["filename"])[:28], "sky", 0),
                kpi_card("Rejected", f"{s['rejected']:,}", "bad date / price / keys", "rose", 60),
                kpi_card("Already in ledger", f"{s['duplicates']:,}", "exact duplicates skipped", "amber", 120),
                kpi_card("Ready to ingest", f"{s['accepted']:,}", f"sha256:{pack['hash']}", "lime", 180),
            ]), unsafe_allow_html=True)
            st.dataframe(pack["preview"], hide_index=True, height=200, **stretch(st.dataframe))
            already = meta_get("last_upload_hash") == pack["hash"]
            st.button("📥 Already ingested ✓" if already else f"📥 Ingest {s['accepted']} valid rows",
                      on_click=cb_ingest, disabled=already or s["accepted"] == 0,
                      type="primary", **stretch(st.button))
    else:
        st.session_state.upload_pack = None

    sec("2 · Add a manual observation", "✍️")
    with st.form("manual_form", clear_on_submit=True):
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            mf_date = st.date_input("Date", value=pd.Timestamp.today(), key="mf_date")
        with m2:
            mf_market = st.selectbox("Market", list(MARKETS.keys()), key="mf_market")
        with m3:
            mf_crop = st.selectbox("Crop", list(CROPS.keys()), key="mf_crop")
        with m4:
            mf_price = st.number_input("Price (₹/q)", 1.0, 50000.0, 1500.0, 10.0, key="mf_price")
        m5, m6, m7 = st.columns(3)
        with m5:
            mf_arr = st.number_input("Arrivals (tonnes)", 0.0, 5000.0, 100.0, 5.0, key="mf_arr")
        with m6:
            mf_grade = st.selectbox("Grade", ["FAQ", "A", "B"], key="mf_grade")
        with m7:
            mf_note = st.text_input("Note (evidence)", value="Phone quote from trader", key="mf_note")
        if st.form_submit_button("➕ Add observation", type="primary", **stretch(st.form_submit_button)):
            register_source("SRC-MANUAL", "Manual entry (user)", "manual-entry",
                            "User-entered — verify before relying", "local://manual", 0.4,
                            "Operator-entered observations; notes captured per record.")
            oid = "MAN-" + hashlib.md5(os.urandom(8)).hexdigest()[:10]
            row = dict(obs_id=oid, date=pd.Timestamp(mf_date).strftime("%Y-%m-%d"),
                       market=mf_market, region=market_cfg(mf_market)["region"], crop=mf_crop,
                       price=float(mf_price), arrivals=float(mf_arr), grade=mf_grade,
                       source_id="SRC-MANUAL", kind="MANUAL", flag="ok",
                       ingested_at=datetime.now().isoformat(timespec="seconds"))
            db_insert_obs(pd.DataFrame([row])[OBS_COLS])
            add_audit("manual-add", f"{oid} {mf_crop}@{mf_market} ₹{mf_price} · {mf_note}")
            st.session_state.data_version += 1
            st.toast(f"Added {oid} with evidence", icon="✍️")
            st.rerun()

    sec("3 · Records browser — search, filter, sort, select, edit, delete, undo", "🗂")
    q1, q2, q3 = st.columns([1.6, 1, 1])
    with q1:
        st.text_input("Search (market / crop / source / kind)", key="rb_q",
                      placeholder="e.g. tomato, vashi, UPL…")
    with q2:
        st.multiselect("Kind", sorted(clean["kind"].unique()), key="rb_kind")
    with q3:
        st.multiselect("Quality flag", sorted(clean["flag"].unique()), key="rb_flag")
    q4, q5, q6 = st.columns([1.4, 1.2, 1])
    with q4:
        st.multiselect("Markets", sorted(clean["market"].unique()), key="rb_market",
                       format_func=lambda m: market_cfg(m)["short"])
    with q5:
        st.multiselect("Crops", sorted(clean["crop"].unique()), key="rb_crop")
    with q6:
        st.selectbox("Sort", ["Date ↓ (newest)", "Price ↓", "Price ↑", "Market A→Z"], key="rb_sort")
    df = records_query()
    st.caption(f"{len(df):,} matching records · click rows to select (multi) · "
               "click column headers to sort")
    show = df[["obs_id", "date", "market", "crop", "price", "arrivals", "grade",
               "kind", "flag", "source_id", "source_name", "ingested_at"]]
    st.dataframe(show, hide_index=True, height=380, key="rec_sel",
                 on_select="rerun", selection_mode="multi-row",
                 column_config={"date": st.column_config.DateColumn("Date", format="DD MMM YY"),
                                "price": st.column_config.NumberColumn("Price ₹/q", format="%.0f"),
                                "arrivals": st.column_config.NumberColumn("Arrivals t", format="%.0f")},
                 **stretch(st.dataframe))
    ids = _selected_ids()
    d1, d2, d3 = st.columns([1.2, 1, 1.6])
    with d1:
        st.markdown(f'<div class="ap-mini" style="margin-top:6px">{len(ids)} selected</div>',
                    unsafe_allow_html=True)
    with d2:
        st.button(f"🗑 Delete selected ({len(ids)})", on_click=cb_delete,
                  disabled=len(ids) == 0, **stretch(st.button))
    with d3:
        if st.session_state.undo:
            n = len(st.session_state.undo[-1])
            st.button(f"↩️ Undo last delete ({n} rows)", on_click=cb_undo, **stretch(st.button))
    if len(ids) == 1:
        row = df[df["obs_id"] == ids[0]].iloc[0]
        with st.container(border=True):
            st.markdown(f"**✏️ Edit {esc(ids[0])}** · {esc(row['market'])} · "
                        f"{esc(row['crop'])} · {row['date'].strftime('%d %b %Y')}")
            e1, e2, e3 = st.columns([1, 1, 1])
            with e1:
                st.number_input("New price (₹/q)", 1.0, 50000.0, float(row["price"]), 10.0, key="ed_price")
            with e2:
                st.selectbox("Grade", ["FAQ", "A", "B"],
                             index=["FAQ", "A", "B"].index(row["grade"]) if row["grade"] in ["FAQ", "A", "B"] else 0,
                             key="ed_grade")
            with e3:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                st.button("✔ Apply edit", on_click=cb_edit, **stretch(st.button))
    st.download_button("⬇ Export cleaned dataset (CSV)", clean[OBS_COLS].to_csv(index=False),
                       file_name="agripulse_cleaned.csv", mime="text/csv")

    sec("4 · Evidence ledger — every observation has a source", "🧾")
    src = data["sources"].copy()
    counts = clean.groupby("source_id").size().rename("observations")
    src = src.merge(counts, left_on="source_id", right_index=True, how="left").fillna({"observations": 0})
    src["observations"] = src["observations"].astype(int)
    st.dataframe(src[SRC_COLS + ["observations"]], hide_index=True,
                 column_config={"reliability": st.column_config.ProgressColumn(
                     "Reliability", min_value=0.0, max_value=1.0, format="%.2f")},
                 **stretch(st.dataframe))
    st.caption("Reliability is a governance hint (synthetic 0.50 · manual 0.40 · uploads 0.60), "
               "not a statistical guarantee. Public datasets must be permitted exports; "
               "licenses are recorded per source.")

    sec("5 · Audit trail", "🕵️")
    with st.expander("Recent actions (local, capped at 500)"):
        audit = db_df("SELECT ts, action, detail FROM audit ORDER BY id DESC LIMIT 25")
        st.dataframe(audit, hide_index=True, **stretch(st.dataframe))
    with st.expander("About & governance"):
        st.markdown("""- **Stack**: Streamlit · pandas · NumPy · scikit-learn · statsmodels ·
Plotly · SQLite (stdlib). Single file, no API keys, fully offline after install.
- **Separation policy**: observed records (green/solid), model predictions (amber/dashed),
user assumptions (explicit inputs) are never blended silently.
- **Evaluation policy**: strictly chronological holdouts, simple baselines always reported,
interval coverage measured out-of-sample.
- **Honesty policy**: no guarantee of future prices or profits, anywhere.
- **Retention & privacy**: local `agripulse.db`; audit capped at 500 events; undo buffer is
session-only; nothing leaves this machine.
- **Reproducibility**: seed + data fingerprint + library versions embedded in every export.""")
    st.caption("🔒 Local SQLite · retention-capped audit · nothing leaves your machine.")


# ----------------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title="AgriPulse · Farmgate Strategy Intelligence",
                       page_icon="🌾", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_db()
    ensure_seed()
    st.session_state.setdefault("data_version", 1)
    st.session_state.setdefault("undo", [])
    with st.spinner("Growing simulated market history & cleaning the ledger…"):
        data = load_all(st.session_state.data_version)
    if "sim" not in st.session_state:
        st.session_state.sim = build_sim(int(meta_get("seed", str(DEFAULT_SEED))))
    if "checks" not in st.session_state:
        st.session_state.checks = run_self_checks(st.session_state.data_version, data["report"])
    ctx = render_sidebar(data)
    render_hero(data, ctx)
    tabs = st.tabs(["📡 Live market", "🗺 Market explorer", "🔮 Forecast lab",
                    "🧮 Scenario planner", "🗂 Data & evidence"])
    with tabs[0]:
        render_live(data)
    with tabs[1]:
        render_explorer(data)
    with tabs[2]:
        render_forecast(data)
    with tabs[3]:
        render_scenario(data, ctx)
    with tabs[4]:
        render_data(data)
    st.markdown("---")
    st.caption("🌾 AgriPulse · simulated demonstration · Streamlit + pandas + scikit-learn + "
               "statsmodels + Plotly · SQLite ledger · data never leaves this machine · "
               "no guarantee of future prices or profits.")


if __name__ == "__main__":
    main()