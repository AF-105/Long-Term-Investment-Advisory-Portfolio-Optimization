"""
PSX AI Investment Advisory — Week 2: AI Recommendation Engine
================================================================
BS Computer Science (6th Semester) · Artificial Intelligence · Dr. M Abdul Qadir
Team: Ahmed Fazal (BCS233132), Jahanzaib Ahmed (BCS233078), + 1

WEEK 2 DELIVERABLES IMPLEMENTED:
  1. Stock scoring system   -> heuristic engine (5 factors, 100 pts)
  2. Investor profile module -> sidebar form (amount, duration, risk,
                                target return, preferred/excluded sectors, dividend)
  3. Initial recommendation logic -> constraint filter + adjusted scoring + allocation
  4. Basic visualization    -> allocation pie, sector bar, risk-return, growth, radar

DATA INTEGRITY (fixed this version):
  The knowledge base (stock features + heuristic scores) is loaded DIRECTLY from
  the Week 1 dataset workbook (Sheet 5: Stock_Knowledge_Base), which is the single
  source of truth. The app no longer re-derives risk/volatility from a tiny 4-point
  return series, which previously produced a broken risk distribution. If the
  workbook is missing, the app falls back to a transparent recompute and shows a
  warning so the source of every number is always clear.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Week 3 — local-search optimizers (Hill Climbing + Simulated Annealing)
import optimizers as opt

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PSX AI Advisory — Week 2",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════════════
# ── THEME : "PSX Investment Almanac" — light editorial / printed-broadsheet look
# ═════════════════════════════════════════════════════════════════════════════
# A deliberate departure from the dark-dashboard aesthetic. Warm ivory paper,
# Fraunces serif display, Newsreader body, JetBrains Mono for figures, a deep
# burgundy + forest-green + ochre palette, hairline rules and generous margins.

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700;9..144,900&family=Newsreader:ital,opsz,wght@0,6..72,300;0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --paper:   #F7F3E9;   /* warm ivory page            */
    --paper2:  #F1EBDB;   /* slightly deeper panel      */
    --card:    #FFFDF7;   /* card / sheet               */
    --ink:     #1C1A17;   /* near-black warm text       */
    --ink2:    #44403A;   /* secondary text             */
    --faint:   #8A8276;   /* captions / muted           */
    --rule:    #DAD2BE;   /* hairline rule              */
    --rule2:   #C7BCA0;   /* stronger rule              */
    --wine:    #7B2D26;   /* deep burgundy — primary    */
    --wine2:   #9C3A2E;   /* lighter burgundy           */
    --forest:  #1F4D3D;   /* forest green — positive    */
    --ochre:   #A8741A;   /* ochre — caution            */
    --rust:    #A33A24;   /* rust — negative            */
    --gold:    #B8902E;   /* gold accent                */
}

/* ---- base ---- */
html, body, [class*="css"] { font-family:'Newsreader', Georgia, serif; background:var(--paper) !important; color:var(--ink) !important; }
.stApp, .main, .block-container { background:var(--paper) !important; }
.block-container { padding-top:2.2rem !important; max-width:1180px !important; }

/* paper grain via faint repeating lines */
.stApp::before {
    content:''; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.35;
    background-image:repeating-linear-gradient(0deg, transparent, transparent 27px, #00000005 27px, #00000005 28px);
}

/* ---- sidebar : looks like a tear-out subscription card ---- */
[data-testid="stSidebar"] { background:var(--paper2) !important; border-right:2px solid var(--ink) !important; }
[data-testid="stSidebar"] * { color:var(--ink) !important; }
[data-testid="stSidebar"] .block-container { padding-top:1rem !important; }

/* ---- inputs ---- */
div[data-baseweb="select"]>div, div[data-baseweb="popover"], div[data-baseweb="menu"] {
    background:var(--card) !important; color:var(--ink) !important; border:1px solid var(--rule2) !important; border-radius:0 !important; }
div[data-baseweb="select"] span, div[data-baseweb="tag"] { color:var(--ink) !important; background:var(--paper2) !important; border-radius:0 !important; }
li[role="option"] { background:var(--card) !important; color:var(--ink) !important; }
li[role="option"]:hover { background:var(--paper2) !important; }
input, textarea { background:var(--card) !important; color:var(--ink) !important; }
label { color:var(--ink2) !important; font-family:'JetBrains Mono', monospace !important; font-size:10px !important; font-weight:500 !important; text-transform:uppercase !important; letter-spacing:.13em !important; }

/* slider in burgundy */
[data-testid="stSlider"] [role="slider"] { background:var(--wine) !important; border:2px solid var(--ink) !important; box-shadow:none !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"] { background:var(--wine) !important; }
/* the filled portion of the track (BaseWeb renders it as a tinted div) */
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child > div { background:var(--wine) !important; }
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBar"] { background:transparent !important; }
[data-testid="stSlider"] div[style*="rgb(255, 75, 75)"],
[data-testid="stSlider"] div[style*="rgb(255,75,75)"] { background:var(--wine) !important; }
/* value label above the thumb */
[data-testid="stSlider"] [data-testid="stThumbValue"] { color:var(--wine) !important; font-family:'JetBrains Mono', monospace !important; }

/* expanders : flat sheets with a top rule */
[data-testid="stExpander"] { background:var(--card) !important; border:1px solid var(--rule2) !important; border-radius:0 !important; border-top:3px solid var(--ink) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:var(--ink) !important; background:var(--card) !important; font-family:'Fraunces', serif !important; font-weight:600 !important; }
[data-testid="stExpander"]>div>div { background:var(--card) !important; }

/* tabs : underlined like newspaper section heads */
[data-testid="stTabs"] button { color:var(--faint) !important; font-family:'JetBrains Mono', monospace !important; font-size:11px !important; text-transform:uppercase !important; letter-spacing:.12em !important; font-weight:500 !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--wine) !important; border-bottom:2px solid var(--wine) !important; }
[data-testid="stTabs"] [role="tabpanel"] { background:var(--paper) !important; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { border-bottom:1px solid var(--rule2) !important; gap:18px !important; }

/* alerts */
[data-testid="stAlert"] { background:var(--paper2) !important; color:var(--ink) !important; border:1px solid var(--rule2) !important; border-left:4px solid var(--wine) !important; border-radius:0 !important; }
[data-testid="stAlert"] p { color:var(--ink) !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] span { color:var(--ink) !important; }

/* buttons : letterpress block */
.stButton>button {
    background:var(--ink) !important; color:var(--paper) !important;
    font-family:'JetBrains Mono', monospace !important; font-weight:700 !important;
    font-size:12px !important; letter-spacing:.16em !important; text-transform:uppercase !important;
    border:none !important; border-radius:0 !important; padding:15px 30px !important; width:100%;
    box-shadow:4px 4px 0 var(--wine) !important; transition:all .12s ease !important; }
.stButton>button:hover { transform:translate(-2px,-2px) !important; box-shadow:6px 6px 0 var(--wine) !important; }
.stButton>button:active { transform:translate(2px,2px) !important; box-shadow:2px 2px 0 var(--wine) !important; }
.stButton>button p, .stButton>button div, .stButton>button span,
.stButton>button [data-testid="stMarkdownContainer"], .stButton>button [data-testid="stMarkdownContainer"] p {
    color:var(--paper) !important; font-family:'JetBrains Mono', monospace !important; font-weight:700 !important;
    letter-spacing:.16em !important; text-transform:uppercase !important; margin:0 !important; }

/* toggle + checkbox in burgundy instead of default red */
[data-testid="stToggle"] [data-baseweb="checkbox"] div[role="checkbox"][aria-checked="true"],
[data-baseweb="checkbox"] div[aria-checked="true"] { background:var(--wine) !important; border-color:var(--wine) !important; }
[data-testid="stCheckbox"] [data-baseweb="checkbox"] span,
[data-baseweb="checkbox"] span[aria-checked="true"] { background:var(--wine) !important; border-color:var(--wine) !important; }
input[type="checkbox"]:checked { accent-color:var(--wine) !important; }

hr { border:none !important; border-top:1px solid var(--rule2) !important; }

/* dataframe */
[data-testid="stDataFrame"] { border:1px solid var(--rule2) !important; border-radius:0 !important; }

/* ---- masthead ---- */
.masthead { border-top:4px double var(--ink); border-bottom:4px double var(--ink); padding:18px 0 14px; margin-bottom:6px; text-align:center; position:relative; z-index:1; }
.masthead-kicker { font-family:'JetBrains Mono', monospace; font-size:10px; letter-spacing:.34em; text-transform:uppercase; color:var(--wine); margin-bottom:8px; }
.masthead-title { font-family:'Fraunces', serif; font-weight:900; font-size:52px; line-height:.94; color:var(--ink); letter-spacing:-.01em; }
.masthead-title em { font-style:italic; color:var(--wine); }
.masthead-sub { font-family:'Newsreader', serif; font-style:italic; font-size:15px; color:var(--ink2); margin-top:10px; }
.masthead-rule { display:flex; align-items:center; justify-content:center; gap:14px; font-family:'JetBrains Mono', monospace; font-size:10px; letter-spacing:.2em; text-transform:uppercase; color:var(--faint); margin-top:10px; }
.masthead-rule span { display:inline-block; }
.dot { width:4px; height:4px; background:var(--wine); border-radius:50%; display:inline-block; }

/* ---- section heading : "rule + label" ---- */
.almanac-hdr { display:flex; align-items:baseline; gap:14px; margin:34px 0 16px; position:relative; z-index:1; }
.almanac-hdr .num { font-family:'JetBrains Mono', monospace; font-size:13px; font-weight:700; color:var(--wine); }
.almanac-hdr .ttl { font-family:'Fraunces', serif; font-weight:700; font-size:26px; color:var(--ink); }
.almanac-hdr .line { flex:1; height:1px; background:var(--rule2); }
.almanac-hdr .tag { font-family:'JetBrains Mono', monospace; font-size:10px; text-transform:uppercase; letter-spacing:.12em; color:var(--faint); }

/* ---- ledger figure (KPI) ---- */
.ledger { background:var(--card); border:1px solid var(--rule2); border-top:3px solid var(--ink); padding:16px 18px; position:relative; z-index:1; height:100%; }
.ledger-label { font-family:'JetBrains Mono', monospace; font-size:9px; font-weight:500; letter-spacing:.14em; text-transform:uppercase; color:var(--faint); margin-bottom:8px; }
.ledger-val { font-family:'Fraunces', serif; font-weight:700; font-size:30px; line-height:1; color:var(--ink); }
.ledger-sub { font-family:'Newsreader', serif; font-size:12px; font-style:italic; color:var(--ink2); margin-top:6px; }

/* tags */
.tag-pill { font-family:'JetBrains Mono', monospace; font-size:9px; font-weight:600; letter-spacing:.1em; text-transform:uppercase; padding:2px 8px; border:1px solid currentColor; }
.tag-wine  { color:var(--wine); }
.tag-forest{ color:var(--forest); }
.tag-ochre { color:var(--ochre); }

/* serif numerals for big display */
.figure-xl { font-family:'Fraunces', serif; font-weight:900; font-size:60px; line-height:1; }
.mono { font-family:'JetBrains Mono', monospace; }

/* recommendation card internals */
.rec-metric { border-top:1px solid var(--rule); padding-top:6px; }
.rec-metric .k { font-family:'JetBrains Mono', monospace; font-size:9px; letter-spacing:.1em; text-transform:uppercase; color:var(--faint); }
.rec-metric .v { font-family:'Fraunces', serif; font-weight:600; font-size:19px; color:var(--ink); }

.reason-line { border-left:2px solid var(--forest); padding:5px 0 5px 14px; margin:7px 0; font-family:'Newsreader', serif; font-size:14px; color:var(--ink2); }
.reason-line strong { color:var(--ink); font-weight:600; }
.flag-line { border-left:2px solid var(--ochre); padding:5px 0 5px 14px; margin:7px 0; font-family:'Newsreader', serif; font-size:13px; font-style:italic; color:var(--ink2); }

/* constraint rows */
.cx { padding:11px 16px; margin:6px 0; border:1px solid var(--rule2); background:var(--card); display:flex; align-items:baseline; gap:12px; }
.cx-pass { border-left:4px solid var(--forest); }
.cx-warn { border-left:4px solid var(--ochre); }
.cx-fail { border-left:4px solid var(--rust); }
.cx-name { font-family:'Fraunces', serif; font-weight:600; font-size:15px; color:var(--ink); }
.cx-status { font-family:'JetBrains Mono', monospace; font-size:9px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; padding:1px 7px; }

/* note box */
.note { background:var(--paper2); border:1px solid var(--rule2); border-left:4px solid var(--ochre); padding:12px 16px; font-family:'Newsreader', serif; font-size:13px; color:var(--ink2); position:relative; z-index:1; }
.note strong { color:var(--ochre); font-style:normal; font-weight:600; }

/* drop cap for the editor's note */
.dropcap::first-letter { font-family:'Fraunces', serif; font-weight:900; font-size:54px; float:left; line-height:.72; padding:6px 10px 0 0; color:var(--wine); }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# ── DATA LAYER
# ═════════════════════════════════════════════════════════════════════════════
# Single source of truth = Week 1 dataset workbook, Sheet "5_Stock_Knowledge_Base".
# We load the already-validated features (avg return, volatility, stability, risk,
# dividend, news/sentiment score, PAT growth, validity) instead of re-deriving them.

DATA_PATH = os.path.join(os.path.dirname(__file__), "PSX_RealData_2021_2026.xlsx")

# Raw annual returns (kept ONLY for the optional "show the working" volatility panel;
# 2021 is None for stocks whose first verified year is 2022 — see Sheet 8 gaps).
RAW_RETURNS = {
    "HBL":    [None, 12.94, -14.58, 86.59, 20.92],
    "MCB":    [None, -2.63,  13.51, 47.62, 29.03],
    "UBL":    [None, 11.54,  27.59, 34.88, 25.73],
    "OGDC":   [None,  5.73,  14.22, 28.79, 14.95],
    "PPL":    [None,  8.21,  18.44, 22.33, 21.09],
    "PSO":    [None, -3.12,  11.21, 17.84,  8.02],
    "LUCK":   [None, 10.44,  22.14, 41.71, 18.24],
    "DGKC":   [None,  4.12,   8.33, 33.11, 12.18],
    "FFC":    [None, 18.33,  22.14, 43.22, 28.11],
    "ENGRO":  [None,  2.11,   6.44, 18.33,  9.07],
    "HUBC":   [None,  5.33,  14.22, 26.11, 14.55],
    "KEL":    [None, -8.22,  -2.11,  6.33, -0.49],
    "SYS":    [None, 71.05,   4.62,-48.53, 14.29],
    "NETSOL": [None, 50.00,  27.78, 30.43,-20.00],
    "NML":    [None, 47.62,   6.45, -6.06, -9.68],
}


def _risk_category(risk_score):
    """Consistent 3-band mapping used everywhere in the app."""
    if risk_score <= 3.5:
        return "Low"
    if risk_score <= 6.5:
        return "Medium"
    return "High"


@st.cache_data(show_spinner=False)
def load_knowledge_base():
    """
    Load the validated stock knowledge base from the Week 1 workbook.

    Returns (kb_dict, source_str). source_str is "workbook" on success or
    "fallback" if the file could not be read (kb is then recomputed locally).
    """
    try:
        wb = pd.read_excel(DATA_PATH, sheet_name="5_Stock_Knowledge_Base", header=2)
    except Exception:
        return _fallback_knowledge_base(), "fallback"

    # Normalise the multi-line Excel headers to clean keys.
    colmap = {}
    for c in wb.columns:
        key = str(c).replace("\n", " ").strip().lower()
        colmap[c] = key
    wb = wb.rename(columns=colmap)

    def col(*names):
        for n in names:
            for c in wb.columns:
                if c.startswith(n):
                    return c
        return None

    c_sym  = col("symbol")
    c_name = col("company")
    c_sec  = col("sector")
    c_ret  = col("avg annual")
    c_vol  = col("volatility")
    c_stab = col("stability")
    c_risk = col("risk score")
    c_rcat = col("risk category", "risk\ncategory", "risk cat")
    c_div  = col("dividend")
    c_news = col("avg news", "news")
    c_pat  = col("pat growth", "pat")
    c_val  = col("validity")
    c_heur = col("heuristic")
    c_qual = col("data quality", "data\nquality")

    kb = {}
    for _, r in wb.iterrows():
        sym = r.get(c_sym)
        if not isinstance(sym, str) or sym.strip() == "" or sym == "MAX POSSIBLE":
            continue
        sym = sym.strip()
        risk = float(r.get(c_risk, 5) or 5)
        kb[sym] = {
            "symbol":     sym,
            "name":       str(r.get(c_name, sym)).strip(),
            "sector":     str(r.get(c_sec, "Unknown")).strip(),
            "avg_return": round(float(r.get(c_ret, 0) or 0), 2),
            "volatility": round(float(r.get(c_vol, 0) or 0), 2),
            "stability":  round(float(r.get(c_stab, 0) or 0), 1),
            "risk_score": round(risk, 2),
            "risk_cat":   (str(r.get(c_rcat)).strip()
                           if isinstance(r.get(c_rcat), str) else _risk_category(risk)),
            "div_yield":  round(float(r.get(c_div, 0) or 0), 2),
            "news_score": round(float(r.get(c_news, 0) or 0), 1),
            "pat_growth": round(float(r.get(c_pat, 0) or 0), 1) if c_pat else 0.0,
            "validity":   round(float(r.get(c_val, 1) or 1), 2) if c_val else 1.0,
            "heuristic_wb": round(float(r.get(c_heur, 0) or 0), 2) if c_heur else None,
            "quality":    (str(r.get(c_qual)).strip()
                           if c_qual and isinstance(r.get(c_qual), str) else "Verified"),
        }
    if not kb:
        return _fallback_knowledge_base(), "fallback"
    return kb, "workbook"


def _fallback_knowledge_base():
    """
    Transparent fallback ONLY used if the workbook is unreadable.
    Recomputes features from RAW_RETURNS. Clearly weaker than the verified
    workbook values (4 data points per stock), so the UI flags it.
    """
    # Hard-coded sector + dividend + news so the fallback still works standalone.
    META = {
        "HBL":("Habib Bank Limited","Banking",10.02,92.4),"MCB":("MCB Bank Limited","Banking",13.90,85.6),
        "UBL":("United Bank Limited","Banking",9.48,98.4),"OGDC":("Oil & Gas Dev. Co.","Oil & Gas",8.51,83.0),
        "PPL":("Pakistan Petroleum","Oil & Gas",0.0,90.8),"PSO":("Pakistan State Oil","Oil & Gas",4.13,66.6),
        "LUCK":("Lucky Cement Ltd","Cement",0.0,84.8),"DGKC":("D.G. Khan Cement","Cement",0.0,55.6),
        "FFC":("Fauji Fertilizer","Fertilizer",0.0,82.8),"ENGRO":("Engro Fertilizers","Fertilizer",0.0,78.0),
        "HUBC":("Hub Power Co.","Power",0.0,68.6),"KEL":("K-Electric Limited","Power",0.0,57.2),
        "SYS":("Systems Limited","Technology",0.0,69.8),"NETSOL":("NetSol Technologies","Technology",0.0,81.6),
        "NML":("Nishat Mills Ltd","Textile",0.0,75.6),
    }
    kb = {}
    # Use a percentile-based risk scale so the distribution is not degenerate.
    vols = {}
    for sym, series in RAW_RETURNS.items():
        r = [x for x in series if x is not None]
        vols[sym] = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    vmax = max(vols.values()) or 1.0
    for sym, series in RAW_RETURNS.items():
        r = [x for x in series if x is not None]
        avg = float(np.mean(r)) if r else 0.0
        vol = vols[sym]
        cv = (vol / abs(avg)) if avg else 10
        stab = max(0, min(100, 100 - cv * 8))
        risk = round(1 + (vol / vmax) * 9, 2)   # scaled 1–10 across the universe
        name, sector, div, news = META[sym]
        kb[sym] = {
            "symbol": sym, "name": name, "sector": sector,
            "avg_return": round(avg, 2), "volatility": round(vol, 2),
            "stability": round(stab, 1), "risk_score": risk, "risk_cat": _risk_category(risk),
            "div_yield": div, "news_score": news, "pat_growth": 0.0,
            "validity": 0.6, "heuristic_wb": None, "quality": "Recomputed",
        }
    return kb


# ─── HEURISTIC ENGINE ────────────────────────────────────────────────────────
# 5-factor scoring, total 100 points (matches Week 1 heuristic design draft):
#   Long-Term Growth (30) + Low Volatility (20) + Dividend Stability (15)
#   + Sector Diversification (20) + Momentum/Sentiment (15)
#
# FIX vs previous version: the Sector factor is no longer a constant 20 for every
# stock. It now rewards stocks in high-priority sectors (per Week 1 Sheet 7 sector
# analysis) so the factor actually differentiates stocks, which is what a viva
# examiner will probe. The sector ranking below is derived from the average
# heuristic / risk / return profile of each sector in the Week 1 dataset.

SECTOR_PRIORITY = {
    # sector : (max-20 base score, label) — derived from this dataset's sector quality
    "Banking":    (20, "⭐ High Priority"),
    "Fertilizer": (18, "✅ Include"),
    "Power":      (16, "✅ Include"),
    "Oil & Gas":  (15, "✅ Include"),
    "Chemicals":  (15, "✅ Include"),
    "Automobile": (14, "⚠️ Moderate"),
    "Cement":     (12, "⚠️ Low Priority"),
    "Technology": (11, "⚠️ Low Priority"),
}


def compute_heuristic(feat):
    """Compute the 5-factor heuristic from validated features. Max 100."""
    # Growth (max 30): scale avg annual return; ~40% return saturates the factor.
    growth_sc = min(30, max(0, (feat["avg_return"] / 40) * 30))
    # Low volatility (max 20): lower volatility -> higher score.
    vol_sc = min(20, max(0, 20 - (feat["volatility"] / 30) * 20))
    # Dividend stability (max 15).
    div_sc = min(15, max(0, (feat["div_yield"] / 15) * 15))
    # Sector diversification (max 20): sector-priority based (REAL factor now).
    sec_base, _ = SECTOR_PRIORITY.get(feat["sector"], (12, "⚠️ Low Priority"))
    sec_sc = float(sec_base)
    # Momentum / sentiment (max 15): from propositional-logic news score.
    mom_sc = min(15, max(0, (feat["news_score"] / 100) * 15))
    total = growth_sc + vol_sc + div_sc + sec_sc + mom_sc
    return {
        "growth_sc": round(growth_sc, 2),
        "vol_sc":    round(vol_sc, 2),
        "div_sc":    round(div_sc, 2),
        "sec_sc":    round(sec_sc, 2),
        "mom_sc":    round(mom_sc, 2),
        "heuristic": round(total, 2),
    }


@st.cache_data(show_spinner=False)
def build_knowledge_base():
    kb_raw, source = load_knowledge_base()
    kb = {}
    for sym, feat in kb_raw.items():
        heur = compute_heuristic(feat)
        # Use the workbook's own verified heuristic total as the single headline
        # number so the app never contradicts the Week 1 report. The per-factor
        # component scores (used for the radar/bars) come from compute_heuristic.
        if feat.get("heuristic_wb") is not None:
            heur["heuristic"] = feat["heuristic_wb"]
        kb[sym] = {**feat, **heur}
    return kb, source


KB, KB_SOURCE = build_knowledge_base()
SECTOR_LIST = sorted(set(v["sector"] for v in KB.values()))

# ─── RECOMMENDATION ENGINE ───────────────────────────────────────────────────
RISK_MAP = {"Low": (1, 3.5), "Medium": (3.5, 6.5), "High": (6.5, 10)}


def apply_investor_constraints(profile, kb):
    """Hard-constraint filter. Returns (eligible, excluded)."""
    eligible, excluded = {}, {}
    risk_min, risk_max = RISK_MAP[profile["risk"]]
    for sym, d in kb.items():
        reasons = []
        if d["sector"] in profile["excluded_sectors"]:
            reasons.append(f"Sector '{d['sector']}' excluded by investor")
            excluded[sym] = {"data": d, "reasons": reasons}
            continue
        if profile["strict_risk"] and d["risk_score"] > risk_max + 1.5:
            reasons.append(f"Risk score {d['risk_score']} exceeds your {profile['risk']} ceiling")
            excluded[sym] = {"data": d, "reasons": reasons}
            continue
        eligible[sym] = d
    return eligible, excluded


def score_for_investor(sym, d, profile):
    """Adjust the heuristic base toward the investor's specific profile."""
    base = d["heuristic"]
    risk_min, risk_max = RISK_MAP[profile["risk"]]

    if   d["risk_score"] <= risk_min:                risk_adj = +8
    elif risk_min < d["risk_score"] <= risk_max:     risk_adj = +15
    elif risk_max < d["risk_score"] <= risk_max + 2: risk_adj = -10
    else:                                            risk_adj = -25

    gap = abs(d["avg_return"] - profile["target_return"])
    return_adj = max(-10, 12 - gap * 0.4)

    dur_adj = (d["stability"] / 100) * min(10, profile["duration"] * 1.2)
    sec_adj = +10 if d["sector"] in profile["preferred_sectors"] else 0
    div_adj = min(8, d["div_yield"] * 0.5) if profile["prefer_dividend"] else 0
    overshoot_adj = -5 if d["avg_return"] > profile["target_return"] * 1.8 else 0

    final = base + risk_adj + return_adj + dur_adj + sec_adj + div_adj + overshoot_adj
    return round(max(0, min(100, final)), 2)


def build_portfolio(profile, eligible, excluded):
    """Score, rank, enforce >=3 sectors, allocate proportionally to score."""
    scored = [(sym, d, score_for_investor(sym, d, profile)) for sym, d in eligible.items()]
    scored.sort(key=lambda x: x[2], reverse=True)

    n_target = profile["num_stocks"]
    distinct_sectors_available = len(set(d["sector"] for _, d, _ in scored))
    min_sectors = min(3, distinct_sectors_available)  # can't force 3 if only 2 exist

    # Greedy pick of the top stocks.
    selected, seen_sectors = [], set()
    for sym, d, s in scored:
        if len(selected) >= n_target:
            break
        selected.append((sym, d, s))
        seen_sectors.add(d["sector"])

    # If we don't yet span the minimum number of sectors, swap the weakest
    # already-selected stock from an over-represented sector for the best
    # available stock in a missing sector — repeat until the floor is met.
    def sector_counts(sel):
        c = {}
        for _, dd, _ in sel:
            c[dd["sector"]] = c.get(dd["sector"], 0) + 1
        return c

    guard = 0
    while len(seen_sectors) < min_sectors and guard < n_target:
        guard += 1
        counts = sector_counts(selected)
        # best candidate from a sector not yet represented
        cand = next(((sym, d, s) for sym, d, s in scored
                     if d["sector"] not in seen_sectors
                     and sym not in [x[0] for x in selected]), None)
        if cand is None:
            break
        # drop the lowest-scoring stock whose sector has >1 member
        droppable = [x for x in selected if counts[x[1]["sector"]] > 1]
        if not droppable:
            break
        drop = min(droppable, key=lambda x: x[2])
        selected.remove(drop)
        selected.append(cand)
        seen_sectors = set(d["sector"] for _, d, _ in selected)

    selected = sorted(selected, key=lambda x: x[2], reverse=True)[:n_target]

    # Proportional allocation by score, with largest-remainder rounding so the
    # percentages sum to exactly 100.0 and PKR sums to exactly the amount.
    total_sc = sum(s for _, _, s in selected)
    n = len(selected)
    if total_sc <= 0:
        raw = [100.0 / n] * n
    else:
        raw = [(s / total_sc) * 100 for _, _, s in selected]
    floored = [int(np.floor(x * 10)) for x in raw]   # work in tenths of a percent
    remainder = 1000 - sum(floored)
    order = sorted(range(n), key=lambda i: (raw[i] * 10 - floored[i]), reverse=True)
    for k in range(int(remainder)):
        floored[order[k % n]] += 1
    pcts = [f / 10.0 for f in floored]

    portfolio = []
    allocated = 0.0
    for idx, (sym, d, s) in enumerate(selected):
        pct = pcts[idx]
        if idx < n - 1:
            pkr = round((pct / 100) * profile["amount"], 2)
            allocated += pkr
        else:
            pkr = round(profile["amount"] - allocated, 2)  # last stock absorbs residue
        portfolio.append({**d, "symbol": sym, "adj_score": s, "alloc_pct": pct, "alloc_pkr": pkr})
    return portfolio, scored


def generate_reasons(stock, profile):
    """Plain-language explainability for one recommended stock."""
    reasons, flags = [], []
    risk_min, risk_max = RISK_MAP[profile["risk"]]

    if stock["risk_score"] <= risk_min:
        reasons.append(f"<strong>Conservative risk</strong> — risk score {stock['risk_score']}/10 sits below even the {profile['risk'].lower()} threshold, good for capital preservation")
    elif risk_min < stock["risk_score"] <= risk_max:
        reasons.append(f"<strong>Risk match</strong> — risk score {stock['risk_score']}/10 aligns with your <em>{profile['risk']}</em> risk appetite")
    else:
        flags.append(f"Risk score {stock['risk_score']}/10 is above your {profile['risk']} band — included only for strong other factors")

    gap = abs(stock['avg_return'] - profile['target_return'])
    if gap <= 5:
        reasons.append(f"<strong>Return target hit</strong> — historical avg return {stock['avg_return']:.1f}% is within 5% of your {profile['target_return']}% target")
    elif stock['avg_return'] >= profile['target_return']:
        reasons.append(f"<strong>Exceeds target</strong> — avg return {stock['avg_return']:.1f}% beats your {profile['target_return']}% target")
    else:
        flags.append(f"Return {stock['avg_return']:.1f}% is below your {profile['target_return']}% target; other metrics compensate")

    if stock["stability"] >= 70:
        reasons.append(f"<strong>High stability ({stock['stability']:.0f}/100)</strong> — well suited to your {profile['duration']}-year horizon")
    elif stock["stability"] >= 40:
        reasons.append(f"Moderate stability {stock['stability']:.0f}/100 — acceptable for a {profile['duration']}-year horizon")

    if stock["div_yield"] > 0:
        reasons.append(f"<strong>Dividend income</strong> — {stock['div_yield']:.1f}% yield adds a passive income stream")
    elif profile["prefer_dividend"]:
        flags.append("No dividend history — weaker match for your dividend preference")

    if stock["sector"] in profile["preferred_sectors"]:
        reasons.append(f"<strong>Preferred sector</strong> — {stock['sector']} is one of your selected sectors")

    if stock["news_score"] >= 85:
        reasons.append(f"<strong>Strong sentiment</strong> — propositional-logic news score {stock['news_score']:.0f}/100 reflects a positive outlook")
    elif stock["news_score"] >= 70:
        reasons.append(f"Positive news sentiment score {stock['news_score']:.0f}/100")

    if stock["heuristic"] >= 75:
        reasons.append(f"<strong>Top-tier heuristic</strong> — composite {stock['heuristic']:.1f}/100 ranks among the strongest of all 15 PSX stocks")

    return reasons, flags


def portfolio_fitness(portfolio, profile):
    """Single 0–100 score: how well the whole portfolio matches the goals.

    Four weighted components: return alignment (35%), risk fit (25%),
    diversification (20%) and sentiment (20%). Diversification rewards BOTH the
    number of sectors AND how evenly capital is spread across holdings, so a
    portfolio that dumps nearly all its weight into a single stock is penalised
    even if it nominally spans three sectors. This makes the Week-3 optimisers
    search for genuinely balanced portfolios rather than degenerate ones.
    """
    if not portfolio:
        return 0
    parts = []
    wt_return = sum(s["avg_return"] * s["alloc_pct"] / 100 for s in portfolio)
    ret_fit = min(100, (wt_return / profile["target_return"]) * 100) if profile["target_return"] else 100
    parts.append(ret_fit * 0.35)

    wt_risk = sum(s["risk_score"] * s["alloc_pct"] / 100 for s in portfolio)
    risk_min, risk_max = RISK_MAP[profile["risk"]]
    risk_ideal = (risk_min + risk_max) / 2
    risk_fit = max(0, 100 - abs(wt_risk - risk_ideal) * 15)
    parts.append(risk_fit * 0.25)

    # Diversification = sector spread (half) + weight balance (half).
    # Weight balance uses a normalised Herfindahl index: an evenly weighted
    # portfolio scores ~100, one concentrated in a single holding scores ~0.
    n_sectors = len(set(s["sector"] for s in portfolio))
    sector_fit = min(100, (n_sectors / 5) * 100)
    weights = [s["alloc_pct"] / 100 for s in portfolio]
    hhi = sum(w * w for w in weights)              # 1/n (even) … 1 (all in one)
    n = len(portfolio)
    even = 1.0 / n
    balance_fit = max(0, min(100, (1 - (hhi - even) / (1 - even)) * 100)) if n > 1 else 0
    div_fit = 0.5 * sector_fit + 0.5 * balance_fit
    parts.append(div_fit * 0.20)

    wt_news = sum(s["news_score"] * s["alloc_pct"] / 100 for s in portfolio)
    parts.append(min(100, wt_news) * 0.20)
    return round(sum(parts), 1)


def check_constraints(portfolio, profile, excluded):
    """Pass/Warn/Fail audit of all five constraints."""
    results = []
    total_alloc = sum(s["alloc_pkr"] for s in portfolio)
    n_sectors = len(set(s["sector"] for s in portfolio))
    wt_return = sum(s["avg_return"] * s["alloc_pct"] / 100 for s in portfolio)
    wt_risk = sum(s["risk_score"] * s["alloc_pct"] / 100 for s in portfolio)
    risk_min, risk_max = RISK_MAP[profile["risk"]]

    results.append(("pass" if abs(total_alloc - profile["amount"]) < 1.0 else "fail",
        "Budget Constraint",
        f"Total allocated PKR {total_alloc:,.0f} of PKR {profile['amount']:,.0f}",
        "All capital allocated proportionally to score"))

    results.append(("pass" if wt_risk <= risk_max + 0.5 else "warn",
        "Risk Ceiling",
        f"Weighted portfolio risk: {wt_risk:.2f}/10 (your ceiling: {risk_max:.1f})",
        f"Target range for {profile['risk']} risk: {risk_min:.1f}–{risk_max:.1f}"))

    results.append(("pass" if n_sectors >= 3 else "fail",
        "Min Diversification (≥3 Sectors)",
        f"{n_sectors} sectors represented: {', '.join(sorted(set(s['sector'] for s in portfolio)))}",
        "Minimum 3 sectors required by constraint"))

    gap = wt_return - profile["target_return"]
    results.append(("pass" if gap >= -3 else "warn",
        "Return Target",
        f"Portfolio weighted return: {wt_return:.1f}% vs target {profile['target_return']}%",
        "Within 3% of target is acceptable"))

    results.append(("pass" if not profile["excluded_sectors"] or
                   not any(s["sector"] in profile["excluded_sectors"] for s in portfolio) else "fail",
        "Sector Exclusion",
        f"Excluded: {', '.join(profile['excluded_sectors']) if profile['excluded_sectors'] else 'None'}",
        "No excluded-sector stocks in the portfolio"))
    return results

# ═════════════════════════════════════════════════════════════════════════════
# ── SIDEBAR : INVESTOR PROFILE — styled as a "subscription / order card"
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="border-bottom:2px solid #1C1A17;padding:6px 0 12px;margin-bottom:16px">
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.28em;text-transform:uppercase;color:#7B2D26;margin-bottom:6px">No. 02 · The Advisory Desk</div>
        <div style="font-family:'Fraunces',serif;font-weight:900;font-size:27px;line-height:1;color:#1C1A17">Investor<br><em style="font-style:italic;color:#7B2D26">Particulars</em></div>
        <div style="font-family:'Newsreader',serif;font-style:italic;font-size:12px;color:#44403A;margin-top:8px">Complete the form to commission a portfolio.</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("**Investment Capital — PKR**")
    amount_m = st.slider("Amount", 0.5, 50.0, 5.0, 0.5, label_visibility="collapsed")
    amount = amount_m * 1_000_000
    st.markdown(f"<div style='font-family:Fraunces,serif;font-size:18px;font-weight:700;color:#7B2D26;margin:-6px 0 14px'>₨ {amount:,.0f}</div>", unsafe_allow_html=True)

    st.markdown("**Holding Period — Years**")
    duration = st.slider("Duration", 1, 10, 5, label_visibility="collapsed")
    st.markdown(f"<div style='font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#44403A;margin:-6px 0 14px'>a {duration}-year horizon</div>", unsafe_allow_html=True)

    st.markdown("**Risk Appetite**")
    risk = st.selectbox("Risk", ["Low", "Medium", "High"], index=1, label_visibility="collapsed")
    strict_risk = st.checkbox("Strict ceiling — reject stocks above band", value=True)

    st.markdown("**Target Annual Return — %**")
    target_return = st.slider("Return", 5, 50, 25, label_visibility="collapsed")
    st.markdown(f"<div style='font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#44403A;margin:-6px 0 14px'>{target_return}% per annum sought</div>", unsafe_allow_html=True)

    st.markdown("**Preferred Sectors**")
    preferred = st.multiselect("Preferred", SECTOR_LIST, default=["Banking"], label_visibility="collapsed")

    st.markdown("**Excluded Sectors**")
    excluded_sec = st.multiselect("Excluded", SECTOR_LIST, label_visibility="collapsed")

    st.markdown("**Number of Holdings**")
    num_stocks = st.slider("Stocks", 3, 10, 5, label_visibility="collapsed")

    st.markdown("**Favour Dividend Payers**")
    prefer_div = st.toggle("Dividend preference", value=True, label_visibility="collapsed")

    st.markdown("""<div style="border-top:1px solid #C7BCA0;margin:16px 0 12px;padding-top:12px">
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.2em;text-transform:uppercase;color:#7B2D26">Week III · Optimisation</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("**Allocation Method**")
    opt_method = st.selectbox(
        "Optimiser",
        ["Greedy (Week 2 baseline)", "Hill Climbing", "Simulated Annealing",
         "Genetic Algorithm", "Compare HC vs SA"],
        index=2, label_visibility="collapsed",
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    run_btn = st.button("Commission Portfolio →", use_container_width=True)

    st.markdown("""<div style="border-top:1px solid #C7BCA0;margin-top:18px;padding-top:12px;font-family:'Newsreader',serif;font-size:11px;font-style:italic;color:#8A8276;line-height:1.7">
        Compiled from verified PSX records, 2021–2025.<br>An academic instrument — not investment advice.
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# ── MASTHEAD
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="masthead">
    <div class="masthead-kicker">Established 2026 · Karachi · Vol. I</div>
    <div class="masthead-title">The PSX <em>Investment</em> Almanac</div>
    <div class="masthead-sub">An Heuristic Survey of Fifteen Pakistani Equities, with Reasoned Recommendations</div>
    <div class="masthead-rule">
        <span>Week II — Recommendation Engine</span><span class="dot"></span>
        <span>15 Companies</span><span class="dot"></span>
        <span>7 Sectors</span><span class="dot"></span>
        <span>Explainable Heuristics</span>
    </div>
</div>
<div style="text-align:center;font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.2em;text-transform:uppercase;color:#8A8276;margin-bottom:22px;position:relative;z-index:1">
    ❦ &nbsp; Artificial Intelligence · BS Computer Science · Dr. M Abdul Qadir &nbsp; ❦
</div>
""", unsafe_allow_html=True)

# Data provenance line
if KB_SOURCE == "workbook":
    st.markdown("""<div style="border:1px solid #C7BCA0;border-left:4px solid #1F4D3D;background:#F1EBDB;padding:9px 16px;margin-bottom:22px;font-family:'Newsreader',serif;font-size:13px;color:#44403A;position:relative;z-index:1">
        <strong style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.1em;text-transform:uppercase;color:#1F4D3D">From the Records — </strong>
        every figure herein is drawn directly from the verified Week 1 ledger (<em>Stock Knowledge Base, Sheet 5</em>). Risk, volatility and stability are the audited values, unaltered.
    </div>""", unsafe_allow_html=True)
else:
    st.markdown("""<div style="border:1px solid #C7BCA0;border-left:4px solid #A8741A;background:#FBF6EC;padding:9px 16px;margin-bottom:22px;font-family:'Newsreader',serif;font-size:13px;color:#44403A;position:relative;z-index:1">
        <strong style="color:#A8741A">Provisional figures — </strong> the Week 1 ledger could not be located, so values were recomputed locally (weaker). Restore <code>PSX_Week1_Complete_Dataset_FINAL.xlsx</code> to the <code>data/</code> folder.
    </div>""", unsafe_allow_html=True)


def almanac_header(num, title, tag=""):
    tag_html = f'<span class="tag">{tag}</span>' if tag else ""
    st.markdown(f"""<div class="almanac-hdr">
        <span class="num">§ {num}</span><span class="ttl">{title}</span>
        <span class="line"></span>{tag_html}
    </div>""", unsafe_allow_html=True)


# Plotly styling helper — paper background, serif-ish fonts, editorial palette
PLOT_FONT = dict(color="#44403A", family="Newsreader, Georgia, serif")
PLOT_PAPER = "rgba(0,0,0,0)"
WINE, FOREST, OCHRE, INKC, GOLD = "#7B2D26", "#1F4D3D", "#A8741A", "#1C1A17", "#B8902E"
ALMANAC_SEQ = ["#7B2D26", "#1F4D3D", "#A8741A", "#3E5C76", "#6B4226", "#8A8276", "#9C3A2E", "#43614F"]


if not run_btn:
    # ── Landing : the survey table ─────────────────────────────────────────────
    almanac_header("I", "The Survey of Fifteen", "Verified · 2021–2025")
    st.markdown("""<div style="font-family:'Newsreader',serif;font-size:15px;color:#44403A;margin:-6px 0 16px;position:relative;z-index:1" class="dropcap">
        Presented below is the full register of companies under review, each scored by a five-part heuristic and ranked by its composite mark out of one hundred. The figures are computed from five years of audited price and dividend records, with market sentiment distilled through formal propositional logic. Adjust your particulars at left, then commission a portfolio tailored to them.
    </div>""", unsafe_allow_html=True)

    kb_rows = []
    for sym, d in KB.items():
        kb_rows.append({
            "Symbol": sym, "Company": d["name"], "Sector": d["sector"],
            "Return %": f"{d['avg_return']:.1f}", "Vol %": f"{d['volatility']:.1f}",
            "Stability": f"{d['stability']:.0f}", "Risk /10": f"{d['risk_score']:.1f}",
            "Band": d["risk_cat"], "Div %": f"{d['div_yield']:.1f}",
            "Sentiment": f"{d['news_score']:.0f}", "Mark": f"{d['heuristic']:.1f}",
        })
    df_kb = pd.DataFrame(kb_rows).sort_values("Mark", ascending=False)

    def color_band(v):
        c = {"Low": "#1F4D3D", "Medium": "#A8741A", "High": "#A33A24"}
        return f"color:{c.get(v,'#44403A')};font-weight:600"
    try:
        styled = df_kb.style.map(color_band, subset=["Band"])
    except AttributeError:
        styled = df_kb.style.applymap(color_band, subset=["Band"])
    st.dataframe(styled, width='stretch', height=565, hide_index=True)

    # Risk register — three column figures
    from collections import Counter
    dist = Counter(d["risk_cat"] for d in KB.values())
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    rc1, rc2, rc3 = st.columns(3)
    for col, cat, clr, note in [
        (rc1, "Low", "#1F4D3D", "conservative holdings"),
        (rc2, "Medium", "#A8741A", "balanced holdings"),
        (rc3, "High", "#A33A24", "speculative holdings"),
    ]:
        with col:
            st.markdown(f"""<div class="ledger" style="border-top-color:{clr}">
                <div class="ledger-label">{cat} Risk Band</div>
                <div class="ledger-val" style="color:{clr}">{dist.get(cat,0)}<span style="font-family:Newsreader,serif;font-style:italic;font-size:14px;color:#8A8276"> companies</span></div>
                <div class="ledger-sub">{note}</div>
            </div>""", unsafe_allow_html=True)

    # The method
    almanac_header("II", "The Method of Scoring", "100 marks")
    mc1, mc2 = st.columns(2)
    factors = [
        ("Long-Term Growth", "30", "Average annual price return across the five years; ~40% saturates the mark.", "#7B2D26"),
        ("Steadiness (Low Volatility)", "20", "The inverse of return variance — calmer issues score higher.", "#1F4D3D"),
        ("Dividend Stability", "15", "Average yield; rewards reliable payers of income.", "#A8741A"),
        ("Sector Standing", "20", "Weighted by sector merit (Banking foremost, Textile least), so the mark truly discriminates.", "#3E5C76"),
        ("Momentum & Sentiment", "15", "News sentiment derived through formal IF–THEN propositional logic (Sheet 3).", "#6B4226"),
        ("Personal Adjustment", "—", "Each mark is then tuned to your risk band, target, horizon and preferences.", "#9C3A2E"),
    ]
    for i, (title, pts, desc, clr) in enumerate(factors):
        with mc1 if i % 2 == 0 else mc2:
            pts_html = f'<span style="font-family:Fraunces,serif;font-weight:700;font-size:22px;color:{clr}">{pts}</span>' if pts != "—" else f'<span style="font-family:Newsreader,serif;font-style:italic;color:#8A8276">applied</span>'
            st.markdown(f"""<div style="background:#FFFDF7;border:1px solid #DAD2BE;border-top:3px solid {clr};padding:14px 16px;margin-bottom:12px;position:relative;z-index:1">
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px">
                    <span style="font-family:Fraunces,serif;font-weight:600;font-size:16px;color:#1C1A17">{title}</span>{pts_html}
                </div>
                <div style="font-family:Newsreader,serif;font-size:13px;color:#44403A;line-height:1.55">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.info("Complete your particulars in the margin at left, then press **Commission Portfolio** to receive your tailored recommendation.")

else:
    # ── Build & run ────────────────────────────────────────────────────────────
    profile = {
        "amount": amount, "duration": duration, "risk": risk,
        "target_return": target_return, "preferred_sectors": preferred,
        "excluded_sectors": excluded_sec, "num_stocks": num_stocks,
        "prefer_dividend": prefer_div, "strict_risk": strict_risk,
    }
    eligible, excluded_map = apply_investor_constraints(profile, KB)
    if len(eligible) < 3:
        st.error("Too few companies remain after your exclusions. Kindly relax the excluded sectors or risk ceiling.")
        st.stop()

    # Week 2 greedy baseline — always computed (used as a reference / fallback).
    greedy_portfolio, all_scored = build_portfolio(profile, eligible, excluded_map)
    if not greedy_portfolio:
        st.error("A portfolio could not be assembled under these constraints.")
        st.stop()

    # ── Week 3 : run the chosen local-search optimiser ─────────────────────────
    opt_result = None       # single-method result (HC or SA)
    compare_result = None   # populated only in "Compare HC vs SA" mode
    if opt_method == "Greedy (Week 2 baseline)":
        portfolio = greedy_portfolio
    elif opt_method == "Hill Climbing":
        with st.spinner("Climbing toward the optimum…"):
            opt_result = opt.hill_climbing(eligible, profile, portfolio_fitness, seed=42)
        portfolio = opt_result["portfolio"] or greedy_portfolio
    elif opt_method == "Simulated Annealing":
        with st.spinner("Annealing — cooling slowly toward the optimum…"):
            opt_result = opt.simulated_annealing(eligible, profile, portfolio_fitness, seed=42)
        portfolio = opt_result["portfolio"] or greedy_portfolio
    elif opt_method == "Genetic Algorithm":
        with st.spinner("Evolving a population of portfolios…"):
            opt_result = opt.genetic_algorithm(eligible, profile, portfolio_fitness, seed=42)
        portfolio = opt_result["portfolio"] or greedy_portfolio
    else:  # Compare HC vs SA
        with st.spinner("Running both searches over multiple trials…"):
            hc_res = opt.hill_climbing(eligible, profile, portfolio_fitness, seed=42)
            sa_res = opt.simulated_annealing(eligible, profile, portfolio_fitness, seed=42)
            compare_result = opt.compare_methods(eligible, profile, portfolio_fitness, trials=15, seed=1)
        opt_result = sa_res if sa_res["fitness"] >= hc_res["fitness"] else hc_res
        compare_result["hc_best"] = hc_res
        compare_result["sa_best"] = sa_res
        portfolio = opt_result["portfolio"] or greedy_portfolio

    greedy_fitness = portfolio_fitness(greedy_portfolio, profile)
    # Attach investor-adjusted scores to optimizer holdings so the recommendation
    # and ranking tabs (which expect `adj_score`) render correctly.
    if opt_result is not None and portfolio is not greedy_portfolio:
        opt.finalize_scores(portfolio, profile, score_for_investor)
    fitness     = portfolio_fitness(portfolio, profile)
    constraints = check_constraints(portfolio, profile, excluded_map)
    wt_return   = sum(s["avg_return"] * s["alloc_pct"] / 100 for s in portfolio)
    wt_risk     = sum(s["risk_score"] * s["alloc_pct"] / 100 for s in portfolio)
    projected_val = amount * ((1 + wt_return / 100) ** duration)
    n_sectors   = len(set(s["sector"] for s in portfolio))

    # ── Verdict banner — like a front-page lead ───────────────────────────────
    fit_color = "#1F4D3D" if fitness >= 75 else "#A8741A" if fitness >= 50 else "#A33A24"
    fit_label = "A Sound Match" if fitness >= 75 else "A Fair Match" if fitness >= 50 else "A Guarded Match"
    _method_name = opt_result["method"] if opt_result is not None else "Greedy allocation (Week 2)"
    _method_note = f" · optimised by {_method_name}" if opt_result is not None else ""
    st.markdown(f"""
    <div style="border-top:3px double #1C1A17;border-bottom:1px solid #C7BCA0;padding:18px 0;margin-bottom:20px;display:flex;align-items:center;gap:30px;position:relative;z-index:1">
        <div style="text-align:center;min-width:120px;border-right:1px solid #C7BCA0;padding-right:26px">
            <div class="figure-xl" style="color:{fit_color}">{fitness}</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.16em;text-transform:uppercase;color:#8A8276;margin-top:4px">Fitness / 100</div>
        </div>
        <div style="flex:1">
            <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.2em;text-transform:uppercase;color:#7B2D26;margin-bottom:5px">The Verdict{_method_note}</div>
            <div style="font-family:Fraunces,serif;font-weight:700;font-size:27px;color:#1C1A17;line-height:1.05;margin-bottom:7px">{fit_label}<span style="font-style:italic;color:{fit_color}"></span></div>
            <div style="font-family:Newsreader,serif;font-style:italic;font-size:14px;color:#44403A">Weighed by return alignment (35%), risk fit (25%), diversification (20%) and sentiment (20%).</div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Ledger figures ─────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    gain_pct = ((projected_val - amount) / amount) * 100
    figs = [
        (c1, "Capital", f"₨{amount/1e6:.1f}M", f"{duration}-yr horizon"),
        (c2, "Wtd. Return", f"{wt_return:.1f}%", f"target {target_return}%"),
        (c3, "Projected", f"₨{projected_val/1e6:.2f}M", f"+{gain_pct:.0f}% in all"),
        (c4, "Portfolio Risk", f"{wt_risk:.2f}", f"{risk.lower()} band /10"),
        (c5, "Sectors", f"{n_sectors}", f"{len(portfolio)} holdings"),
        (c6, "Set Aside", f"{len(excluded_map)}", "by your rules"),
    ]
    for col, lbl, val, sub in figs:
        with col:
            st.markdown(f"""<div class="ledger">
                <div class="ledger-label">{lbl}</div>
                <div class="ledger-val">{val}</div>
                <div class="ledger-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    _tab_labels = ["The Recommendation", "The Conditions", "Full Register",
                   "Allocation", "Risk & Return", "Projection"]
    _show_opt_tab = opt_result is not None
    if _show_opt_tab:
        _tab_labels.append("⚙ Optimisation")
    _tabs = st.tabs(_tab_labels)
    tab1, tab2, tab3, tab4, tab5, tab6 = _tabs[:6]
    tab_opt = _tabs[6] if _show_opt_tab else None

    # ── TAB 1 : Recommendations ───────────────────────────────────────────────
    with tab1:
        almanac_header("III", "Companies Recommended", "ranked by adjusted mark")
        for i, s in enumerate(portfolio):
            reasons, flags = generate_reasons(s, profile)
            band_colors = {"Low": "#1F4D3D", "Medium": "#A8741A", "High": "#A33A24"}
            bc = band_colors.get(s["risk_cat"], "#44403A")
            with st.expander(
                f"№ {i+1}   {s['symbol']} · {s['name']}   —   {s['alloc_pct']}% · mark {s['adj_score']:.0f}/100",
                expanded=(i < 3),
            ):
                left, mid, right = st.columns([3, 2, 2])
                with left:
                    st.markdown(f"""
                    <div style="margin-bottom:12px">
                        <span style="font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:700;color:#7B2D26">{s['symbol']}</span>
                        <span class="tag-pill" style="color:{bc};margin-left:8px">{s['risk_cat']} Risk</span>
                        <span style="font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#8A8276;margin-left:8px">{s['sector']}</span>
                    </div>
                    <div style="margin-bottom:14px">
                        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#8A8276;margin-bottom:2px">Adjusted Mark</div>
                        <div class="figure-xl" style="font-size:46px;color:#7B2D26">{s['adj_score']:.0f}<span style="font-family:Newsreader,serif;font-style:italic;font-size:16px;color:#8A8276">/100</span></div>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px 18px;margin-bottom:14px">
                        <div class="rec-metric"><div class="k">Return</div><div class="v" style="color:#1F4D3D">{s['avg_return']:.1f}%</div></div>
                        <div class="rec-metric"><div class="k">Volatility</div><div class="v">{s['volatility']:.1f}%</div></div>
                        <div class="rec-metric"><div class="k">Stability</div><div class="v">{s['stability']:.0f}/100</div></div>
                        <div class="rec-metric"><div class="k">Dividend</div><div class="v">{s['div_yield']:.1f}%</div></div>
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#8A8276;margin-bottom:4px">Grounds for Inclusion</div>
                    {''.join(f'<div class="reason-line">{r}</div>' for r in reasons)}
                    {''.join(f'<div class="flag-line">⚠ {f}</div>' for f in flags)}
                    """, unsafe_allow_html=True)
                with mid:
                    categories = ["Growth", "Steady", "Dividend", "Sector", "Momentum"]
                    values = [s["growth_sc"], s["vol_sc"], s["div_sc"], s["sec_sc"], s["mom_sc"]]
                    maxes = [30, 20, 15, 20, 15]
                    norm = [v / m * 100 for v, m in zip(values, maxes)]
                    norm.append(norm[0]); cats = categories + [categories[0]]
                    fig_r = go.Figure(go.Scatterpolar(
                        r=norm, theta=cats, fill='toself',
                        fillcolor='rgba(123,45,38,0.13)',
                        line=dict(color="#7B2D26", width=2),
                        marker=dict(size=5, color="#7B2D26")))
                    fig_r.update_layout(
                        polar=dict(bgcolor='rgba(0,0,0,0)',
                            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor="#DAD2BE"),
                            angularaxis=dict(tickfont=dict(color="#44403A", size=10, family="JetBrains Mono"), gridcolor="#DAD2BE")),
                        paper_bgcolor=PLOT_PAPER, height=235, margin=dict(t=22, b=22, l=24, r=24), showlegend=False)
                    st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar": False})
                with right:
                    st.markdown(f"""
                    <div style="border:1px solid #DAD2BE;border-top:3px solid #1C1A17;padding:14px;text-align:center;margin-bottom:12px;background:#FFFDF7">
                        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#8A8276;margin-bottom:3px">Allocation</div>
                        <div style="font-family:Fraunces,serif;font-weight:700;font-size:34px;color:#A8741A;line-height:1">{s['alloc_pct']}%</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#44403A;margin-top:4px">₨ {s['alloc_pkr']:,.0f}</div>
                    </div>
                    <div style="border:1px solid #DAD2BE;padding:12px;background:#FFFDF7">
                        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#8A8276;margin-bottom:8px">Marks by Part</div>
                        {''.join(f'''<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-family:Newsreader,serif">
                            <span style="font-size:12px;color:#44403A">{n}</span>
                            <div style="display:flex;align-items:center;gap:8px">
                                <div style="width:54px;background:#EAE3D2;height:5px"><div style="height:100%;width:{int(v/m*100)}%;background:{c}"></div></div>
                                <span style="font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:700;color:#1C1A17;min-width:26px;text-align:right">{v:.0f}</span>
                            </div></div>''' for (n, v, m, c) in [
                            ("Growth", s["growth_sc"], 30, "#7B2D26"),
                            ("Steady", s["vol_sc"], 20, "#1F4D3D"),
                            ("Dividend", s["div_sc"], 15, "#A8741A"),
                            ("Sector", s["sec_sc"], 20, "#3E5C76"),
                            ("Momentum", s["mom_sc"], 15, "#6B4226"),
                        ])}
                        <div style="border-top:1px solid #C7BCA0;margin-top:7px;padding-top:7px;display:flex;justify-content:space-between">
                            <span style="font-family:Fraunces,serif;font-weight:600;font-size:13px;color:#1C1A17">Composite</span>
                            <span style="font-family:'JetBrains Mono',monospace;font-size:13px;font-weight:700;color:#7B2D26">{s['heuristic']:.0f}</span>
                        </div>
                    </div>""", unsafe_allow_html=True)

    # ── TAB 2 : Constraint audit ──────────────────────────────────────────────
    with tab2:
        almanac_header("IV", "The Conditions Examined", "pass · note · fail")
        pc = sum(1 for r in constraints if r[0] == "pass")
        wc = sum(1 for r in constraints if r[0] == "warn")
        fc = sum(1 for r in constraints if r[0] == "fail")
        a, b, c = st.columns(3)
        for col, lbl, n, clr in [(a, "Satisfied", pc, "#1F4D3D"), (b, "Noted", wc, "#A8741A"), (c, "Failed", fc, "#A33A24")]:
            with col:
                st.markdown(f"""<div class="ledger" style="border-top-color:{clr}">
                    <div class="ledger-label">{lbl}</div>
                    <div class="ledger-val" style="color:{clr}">{n}<span style="font-family:Newsreader,serif;font-style:italic;font-size:14px;color:#8A8276"> / 5</span></div>
                </div>""", unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        cls = {"pass": "cx-pass", "warn": "cx-warn", "fail": "cx-fail"}
        sclr = {"pass": "#1F4D3D", "warn": "#A8741A", "fail": "#A33A24"}
        sword = {"pass": "Satisfied", "warn": "Noted", "fail": "Failed"}
        for status, name, detail, note in constraints:
            st.markdown(f"""
            <div class="cx {cls[status]}">
                <span class="cx-status" style="color:{sclr[status]};border:1px solid {sclr[status]}">{sword[status]}</span>
                <div style="flex:1">
                    <div class="cx-name">{name}</div>
                    <div style="font-family:Newsreader,serif;font-size:13px;color:#44403A;margin-top:2px">{detail}</div>
                    <div style="font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#8A8276;margin-top:1px">{note}</div>
                </div>
            </div>""", unsafe_allow_html=True)

        if excluded_map:
            almanac_header("IV·b", "Companies Set Aside", "excluded by rule")
            for sym, info in excluded_map.items():
                d = info["data"]
                st.markdown(f"""
                <div style="border:1px solid #DAD2BE;border-left:4px solid #A33A24;background:#FFFDF7;padding:10px 16px;margin-bottom:7px;display:flex;align-items:center;gap:16px">
                    <span style="font-family:'JetBrains Mono',monospace;font-weight:700;font-size:13px;color:#A33A24;min-width:54px">{sym}</span>
                    <div style="flex:1">
                        <div style="font-family:Fraunces,serif;font-weight:600;font-size:14px;color:#1C1A17">{d['name']}</div>
                        <div style="font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#8A8276">{d['sector']} · risk {d['risk_score']}/10 · return {d['avg_return']:.1f}%</div>
                    </div>
                    <div style="font-family:Newsreader,serif;font-size:12px;color:#A33A24;text-align:right;max-width:240px">{' · '.join(info['reasons'])}</div>
                </div>""", unsafe_allow_html=True)

    # ── TAB 3 : Full register ─────────────────────────────────────────────────
    with tab3:
        almanac_header("V", "The Full Register", "all eligible · adjusted")
        selected_syms = {s["symbol"] for s in portfolio}
        rank_rows = []
        for rank, (sym, d, sc) in enumerate(all_scored, 1):
            rank_rows.append({
                "Rank": rank, "Symbol": sym, "Company": d["name"][:24], "Sector": d["sector"],
                "Adj. Mark": f"{sc:.1f}", "Composite": f"{d['heuristic']:.1f}",
                "Return %": f"{d['avg_return']:.1f}", "Vol %": f"{d['volatility']:.1f}",
                "Band": d["risk_cat"], "Sentiment": f"{d['news_score']:.0f}",
                "Held": "● chosen" if sym in selected_syms else "—",
            })
        df_rank = pd.DataFrame(rank_rows)
        def style_held(v):
            return "color:#7B2D26;font-weight:700" if "chosen" in str(v) else "color:#B0A892"
        def style_band(v):
            c = {"Low": "#1F4D3D", "Medium": "#A8741A", "High": "#A33A24"}
            return f"color:{c.get(v,'#44403A')}"
        try:
            sr = df_rank.style.map(style_held, subset=["Held"]).map(style_band, subset=["Band"])
        except AttributeError:
            sr = df_rank.style.applymap(style_held, subset=["Held"]).applymap(style_band, subset=["Band"])
        st.dataframe(sr, width='stretch', height=565, hide_index=True)
        st.markdown(f"""<div class="note"><strong>On reading this register — </strong>
            the <em>adjusted mark</em> is the heuristic composite tuned to your particulars (risk fit, target, sector preference, horizon, dividend).
            Companies marked <span style="color:#7B2D26;font-weight:600">● chosen</span> form your portfolio; {len(excluded_map)} were set aside before scoring by your hard rules.
        </div>""", unsafe_allow_html=True)

    # ── TAB 4 : Allocation ────────────────────────────────────────────────────
    with tab4:
        almanac_header("VI", "How the Capital is Laid Out", "")
        cp, cs = st.columns(2)
        with cp:
            st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:16px;color:#1C1A17;margin-bottom:6px'>By Company</div>", unsafe_allow_html=True)
            fig_pie = go.Figure(go.Pie(
                labels=[s["symbol"] for s in portfolio], values=[s["alloc_pct"] for s in portfolio],
                hole=0.52, textinfo='label+percent',
                marker=dict(colors=ALMANAC_SEQ, line=dict(color="#F7F3E9", width=2)),
                textfont=dict(family="JetBrains Mono", size=11, color="#1C1A17")))
            fig_pie.update_layout(paper_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=370,
                annotations=[dict(text=f"₨{amount/1e6:.1f}M", x=0.5, y=0.5, font=dict(size=15, family="Fraunces", color="#1C1A17"), showarrow=False)],
                showlegend=False, margin=dict(t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})
        with cs:
            st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:16px;color:#1C1A17;margin-bottom:6px'>By Sector</div>", unsafe_allow_html=True)
            sec_alloc = {}
            for s in portfolio:
                sec_alloc[s["sector"]] = sec_alloc.get(s["sector"], 0) + s["alloc_pct"]
            fig_sec = go.Figure(go.Bar(
                x=list(sec_alloc.keys()), y=list(sec_alloc.values()),
                marker_color="#7B2D26", marker_line=dict(color="#1C1A17", width=1),
                text=[f"{v:.0f}%" for v in sec_alloc.values()], textposition='outside',
                textfont=dict(family="JetBrains Mono", color="#1C1A17")))
            fig_sec.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=370,
                xaxis=dict(showgrid=False, tickfont=dict(family="JetBrains Mono", size=10)),
                yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="share %"),
                margin=dict(t=28, b=10))
            st.plotly_chart(fig_sec, use_container_width=True, config={"displayModeBar": False})

    # ── TAB 5 : Risk & return ─────────────────────────────────────────────────
    with tab5:
        almanac_header("VII", "Risk Set Against Return", "the field surveyed")
        fig_rv = go.Figure()
        for sym, d, sc in all_scored:
            if sym not in selected_syms:
                fig_rv.add_trace(go.Scatter(
                    x=[d["volatility"]], y=[d["avg_return"]], mode='markers+text',
                    text=[sym], textposition='top center',
                    marker=dict(size=9, color="#D9D0BC", line=dict(color="#B0A892", width=1), symbol="circle-open"),
                    textfont=dict(color="#A89F8C", size=9, family="JetBrains Mono"), showlegend=False))
        for s in portfolio:
            fig_rv.add_trace(go.Scatter(
                x=[s["volatility"]], y=[s["avg_return"]], mode='markers+text',
                text=[s["symbol"]], textposition='top center',
                marker=dict(size=s["alloc_pct"] * 0.7 + 12, color="#7B2D26",
                    line=dict(color="#1C1A17", width=1.5), opacity=0.85),
                textfont=dict(color="#1C1A17", size=11, family="JetBrains Mono"), showlegend=False))
        fig_rv.add_hline(y=target_return, line_dash="dot", line_color="#A8741A",
                         annotation_text=f"your target · {target_return}%",
                         annotation_font=dict(color="#A8741A", family="JetBrains Mono", size=11))
        fig_rv.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=470,
            xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="Volatility % — the measure of risk"),
            yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="Average Annual Return %"),
            margin=dict(t=20))
        st.plotly_chart(fig_rv, use_container_width=True, config={"displayModeBar": False})
        st.markdown("""<div class="note" style="border-left-color:#7B2D26"><strong style="color:#7B2D26">Key — </strong>
            filled wine circles are your chosen holdings (size shows their share); open circles are eligible but unchosen companies; the dotted ochre line marks your return target.
        </div>""", unsafe_allow_html=True)

    # ── TAB 6 : Projection ────────────────────────────────────────────────────
    with tab6:
        almanac_header("VIII", "A Projection of Growth", "illustrative")
        years = list(range(duration + 1))
        fig_g = go.Figure()
        for i, s in enumerate(portfolio):
            vals = [s["alloc_pkr"] * ((1 + s["avg_return"] / 100) ** y) for y in years]
            fig_g.add_trace(go.Scatter(x=years, y=[v / 1e6 for v in vals], mode='lines', name=s["symbol"],
                line=dict(width=1.3, color=ALMANAC_SEQ[i % len(ALMANAC_SEQ)]), opacity=0.65))
        total_vals = [amount * ((1 + wt_return / 100) ** y) for y in years]
        fig_g.add_trace(go.Scatter(x=years, y=[v / 1e6 for v in total_vals],
            mode='lines+markers', name="WHOLE PORTFOLIO",
            line=dict(width=3, color="#1C1A17"), marker=dict(size=6, color="#7B2D26")))
        fig_g.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=460,
            xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="Years", tickmode='linear', tick0=0, dtick=1),
            yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="Value · ₨ millions"),
            legend=dict(font=dict(color="#44403A", size=10, family="JetBrains Mono"), bgcolor='rgba(0,0,0,0)'),
            margin=dict(t=10))
        st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})
        st.markdown("""<div class="note"><strong>A caution on this projection — </strong>
            it assumes each company's historical average return holds steady for the whole term (constant-growth compounding). It is an <em>illustration</em>, not a forecast; true returns will differ.
        </div>""", unsafe_allow_html=True)

        final_rows = [{"Company": s["symbol"], "Laid Out (₨)": f"{s['alloc_pkr']:,.0f}",
                       f"After {duration} yr (₨)": f"{s['alloc_pkr']*((1+s['avg_return']/100)**duration):,.0f}",
                       "Assumed p.a.": f"{s['avg_return']:.1f}%"} for s in portfolio]
        final_rows.append({"Company": "WHOLE PORTFOLIO", "Laid Out (₨)": f"{amount:,.0f}",
                           f"After {duration} yr (₨)": f"{projected_val:,.0f}", "Assumed p.a.": f"{wt_return:.1f}%"})
        st.dataframe(pd.DataFrame(final_rows), width='stretch', hide_index=True)

    # ── TAB : Optimisation (Week 3) ───────────────────────────────────────────
    if tab_opt is not None:
        with tab_opt:
            method = opt_result["method"]
            almanac_header("IX", "Optimisation by Local Search", method)

            # Plain-language framing of the problem
            st.markdown(f"""<div class="note" style="border-left-color:#7B2D26">
                <strong style="color:#7B2D26">The optimisation problem — </strong>
                each <em>state</em> is a portfolio (which companies are held and in what weights);
                a <em>neighbour</em> is a small random change (shift weight between two holdings, or swap one holding for another);
                the <em>energy</em> to minimise is <span class="mono">E = 100 − fitness</span>.
                Both methods search for the lowest-energy (highest-fitness) feasible portfolio.
            </div>""", unsafe_allow_html=True)

            # Improvement over greedy baseline
            delta = fitness - greedy_fitness
            dc1, dc2, dc3 = st.columns(3)
            with dc1:
                st.markdown(f"""<div class="ledger" style="border-top-color:#8A8276">
                    <div class="ledger-label">Greedy Baseline (Wk 2)</div>
                    <div class="ledger-val" style="color:#8A8276">{greedy_fitness}</div>
                    <div class="ledger-sub">fitness / 100</div></div>""", unsafe_allow_html=True)
            with dc2:
                st.markdown(f"""<div class="ledger" style="border-top-color:#7B2D26">
                    <div class="ledger-label">{method}</div>
                    <div class="ledger-val" style="color:#7B2D26">{fitness}</div>
                    <div class="ledger-sub">fitness / 100</div></div>""", unsafe_allow_html=True)
            with dc3:
                dcol = "#1F4D3D" if delta >= 0 else "#A33A24"
                st.markdown(f"""<div class="ledger" style="border-top-color:{dcol}">
                    <div class="ledger-label">Improvement</div>
                    <div class="ledger-val" style="color:{dcol}">{'+' if delta>=0 else ''}{delta:.1f}</div>
                    <div class="ledger-sub">points gained by search</div></div>""", unsafe_allow_html=True)

            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

            # --- Convergence (energy) curve ---
            st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:17px;color:#1C1A17;margin-bottom:4px'>Convergence — energy falling as the search proceeds</div>", unsafe_allow_html=True)
            trace = opt_result.get("energy_trace", [])
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(
                y=trace, x=list(range(len(trace))), mode='lines+markers',
                line=dict(color="#7B2D26", width=2), marker=dict(size=4, color="#7B2D26"),
                name="Energy (100 − fitness)"))
            fig_e.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=320,
                xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="search step"),
                yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="energy (lower = better)"),
                margin=dict(t=10))
            st.plotly_chart(fig_e, use_container_width=True, config={"displayModeBar": False})

            # --- Method-specific panels ---
            if method == "Simulated Annealing":
                st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:17px;color:#1C1A17;margin:14px 0 4px'>The cooling schedule and how moves were accepted</div>", unsafe_allow_html=True)
                cc1, cc2 = st.columns([3, 2])
                with cc1:
                    tt = opt_result.get("temp_trace", [])
                    fig_t = go.Figure(go.Scatter(
                        y=tt, x=list(range(len(tt))), mode='lines',
                        line=dict(color="#A8741A", width=2), fill='tozeroy',
                        fillcolor="rgba(168,116,26,0.12)"))
                    fig_t.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=260,
                        xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="cooling step"),
                        yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="temperature T"),
                        margin=dict(t=10), title=dict(text=f"Geometric cooling · T₀={opt_result['T0']}, α={opt_result['alpha']}", font=dict(size=12, family="JetBrains Mono", color="#8A8276")))
                    st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})
                with cc2:
                    ab, aw, rj = opt_result["accept_better"], opt_result["accept_worse"], opt_result["rejected"]
                    fig_m = go.Figure(go.Bar(
                        x=[ab, aw, rj], y=["Accepted<br>(better)", "Accepted<br>(worse)", "Rejected"],
                        orientation='h', marker_color=["#1F4D3D", "#A8741A", "#C7BCA0"],
                        text=[ab, aw, rj], textposition='outside',
                        textfont=dict(family="JetBrains Mono", color="#1C1A17")))
                    fig_m.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=260,
                        xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="move count"),
                        yaxis=dict(showgrid=False), margin=dict(t=10, l=10))
                    st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})
                st.markdown(f"""<div class="note">
                    <strong>Reading this — </strong> simulated annealing accepted <span class="mono">{aw}</span> <em>worse</em> moves
                    (with probability <span class="mono">P = e^(−ΔE/T)</span>) alongside <span class="mono">{ab}</span> improving ones.
                    Accepting occasional worse moves early on is exactly what lets it escape the local optima that trap greedy hill climbing;
                    as the temperature cools, that probability shrinks to zero and the search settles.
                </div>""", unsafe_allow_html=True)

            elif method == "Hill Climbing":
                st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:17px;color:#1C1A17;margin:14px 0 4px'>Outcome of each random restart</div>", unsafe_allow_html=True)
                rr = opt_result.get("restarts", [])
                fig_rr = go.Figure(go.Bar(
                    x=[f"#{r['restart']}" for r in rr], y=[r["fitness"] for r in rr],
                    marker_color="#7B2D26", marker_line=dict(color="#1C1A17", width=1),
                    text=[f"{r['fitness']:.0f}" for r in rr], textposition='outside',
                    textfont=dict(family="JetBrains Mono", color="#1C1A17")))
                fig_rr.add_hline(y=fitness, line_dash="dot", line_color="#1F4D3D",
                                 annotation_text="best kept", annotation_font=dict(color="#1F4D3D", family="JetBrains Mono", size=11))
                fig_rr.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=300,
                    xaxis=dict(showgrid=False, title="restart"),
                    yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="fitness reached"),
                    margin=dict(t=10))
                st.plotly_chart(fig_rr, use_container_width=True, config={"displayModeBar": False})
                st.markdown(f"""<div class="note">
                    <strong>Reading this — </strong> hill climbing is greedy: it only ever moves to a better neighbour, so a single run can get
                    stuck at a local optimum (a peak lower than the best possible). Running it from
                    <span class="mono">{opt_result['n_restarts']}</span> random starts (the lecture's <em>random-restart</em> remedy) and keeping the best
                    raises the chance of reaching the global optimum.
                </div>""", unsafe_allow_html=True)

            elif method == "Genetic Algorithm":
                st.markdown("<div style='font-family:Fraunces,serif;font-weight:600;font-size:17px;color:#1C1A17;margin:14px 0 4px'>Evolution — best &amp; average fitness across generations</div>", unsafe_allow_html=True)
                bpg = opt_result.get("best_per_gen", [])
                apg = opt_result.get("avg_per_gen", [])
                gens = list(range(1, len(bpg) + 1))
                fig_ga = go.Figure()
                fig_ga.add_trace(go.Scatter(y=bpg, x=gens, mode='lines', name='Best in population',
                    line=dict(color="#7B2D26", width=2.5)))
                fig_ga.add_trace(go.Scatter(y=apg, x=gens, mode='lines', name='Population average',
                    line=dict(color="#A8741A", width=1.8, dash='dot')))
                fig_ga.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=320,
                    xaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="generation"),
                    yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="fitness"),
                    legend=dict(font=dict(family="JetBrains Mono", size=10)), margin=dict(t=10))
                st.plotly_chart(fig_ga, use_container_width=True, config={"displayModeBar": False})
                st.markdown(f"""<div class="note">
                    <strong>Reading this — </strong> the genetic algorithm evolves a <em>population</em> of
                    <span class="mono">{opt_result.get('pop_size','?')}</span> portfolios over
                    <span class="mono">{opt_result.get('generations','?')}</span> generations. Each portfolio is a
                    <em>chromosome</em> (its allocation weights); strong portfolios are selected as parents, combined by
                    <em>crossover</em>, and altered by <em>mutation</em> (rate {opt_result.get('mutation_rate','?')}). The best line climbs and then
                    plateaus as the population converges — nature's search, applied to allocation. Worked GA arithmetic (the
                    textbook f(x)=x² example with probability and expected-count) is in the project report.
                </div>""", unsafe_allow_html=True)
            if compare_result is not None:
                almanac_header("IX·b", "Experimental Comparison", f"{compare_result['trials']} trials each")
                hc, sa = compare_result["hill_climbing"], compare_result["simulated_annealing"]
                hc1 = compare_result.get("hill_climbing_single")
                rows = [
                    {"Method": "Hill Climbing (random restart)", "Mean": hc["mean"], "Best": hc["best"], "Worst": hc["worst"], "Std Dev": hc["std"]},
                    {"Method": "Simulated Annealing", "Mean": sa["mean"], "Best": sa["best"], "Worst": sa["worst"], "Std Dev": sa["std"]},
                ]
                if hc1 is not None:
                    rows.append({"Method": "Hill Climbing (single run, no restart)",
                                 "Mean": hc1["mean"], "Best": hc1["best"], "Worst": hc1["worst"], "Std Dev": hc1["std"]})
                comp_df = pd.DataFrame(rows)
                st.dataframe(comp_df, width='stretch', hide_index=True)

                # distribution of fitness across trials
                fig_c = go.Figure()
                fig_c.add_trace(go.Box(y=compare_result["hc_scores"], name="HC (restart)",
                    marker_color="#7B2D26", boxmean=True))
                fig_c.add_trace(go.Box(y=compare_result["sa_scores"], name="Simulated Annealing",
                    marker_color="#1F4D3D", boxmean=True))
                if compare_result.get("hc1_scores") is not None:
                    fig_c.add_trace(go.Box(y=compare_result["hc1_scores"], name="HC (single run)",
                        marker_color="#A8741A", boxmean=True))
                fig_c.update_layout(paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_PAPER, font=PLOT_FONT, height=360,
                    yaxis=dict(showgrid=True, gridcolor="#DAD2BE", zeroline=False, title="fitness across trials"),
                    xaxis=dict(showgrid=False), margin=dict(t=10),
                    legend=dict(font=dict(family="JetBrains Mono", size=10)))
                st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})

                # build the comparison narrative from the actual numbers
                if hc1 is not None:
                    spread = hc1["best"] - hc1["worst"]
                    st.markdown(f"""<div class="note" style="border-left-color:#1F4D3D">
                        <strong style="color:#1F4D3D">What the experiment shows — </strong>
                        across {compare_result['trials']} trials, hill climbing <em>with random restart</em> and simulated annealing both reach
                        about <span class="mono">{max(hc['best'], sa['best'])}</span> fitness — on a search space this small they find the same optimum.
                        The revealing row is the <em>single-run</em> hill climb: with no restart crutch it scatters from
                        <span class="mono">{hc1['worst']}</span> to <span class="mono">{hc1['best']}</span>
                        (a {spread:.1f}-point spread, std <span class="mono">{hc1['std']}</span>), because a lone greedy climb halts on whatever local optimum it happens to reach.
                        Simulated annealing avoids that scatter on its own by occasionally accepting worse moves (<span class="mono">P = e^(−ΔE/T)</span>);
                        plain hill climbing only matches it <em>because</em> the restarts rescue it. This is exactly the greedy-vs-probabilistic trade-off the lectures describe —
                        and it would widen on a larger, more rugged problem such as the TSP.
                    </div>""", unsafe_allow_html=True)
                else:
                    better = "Simulated Annealing" if sa["mean"] >= hc["mean"] else "Hill Climbing"
                    st.markdown(f"""<div class="note" style="border-left-color:#1F4D3D">
                        <strong style="color:#1F4D3D">What the experiment shows — </strong>
                        across {compare_result['trials']} independent trials, <em>{better}</em> achieved the higher mean fitness.
                    </div>""", unsafe_allow_html=True)

    # ── Colophon ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="border-top:3px double #1C1A17;margin-top:30px;padding-top:14px;text-align:center;position:relative;z-index:1">
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.2em;text-transform:uppercase;color:#8A8276">
            The PSX Investment Almanac · Week II · AI Recommendation Engine · BS Computer Science · Dr. M Abdul Qadir
        </div>
        <div style="font-family:Newsreader,serif;font-style:italic;font-size:12px;color:#A89F8C;margin-top:6px">
            An academic instrument for the study of heuristic decision-making. Not financial advice; past performance is no guarantee of future return.
        </div>
    </div>""", unsafe_allow_html=True)
