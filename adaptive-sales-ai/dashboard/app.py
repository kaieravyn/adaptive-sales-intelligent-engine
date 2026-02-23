"""
dashboard/app.py
================
Streamlit dashboard for the Adaptive Sales Intelligence Engine (ASIE).

Design:
  - Dark terminal/intelligence aesthetic
  - IBM Plex font family
  - All custom HTML rendered with unsafe_allow_html=True
  - Native st.dataframe for customer priority list (no HTML rendering issues)
  - Auto-detects and rebuilds stale data if categories have changed

Run from project root:
    streamlit run dashboard/app.py

Author: ASIE Project
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ── Verified imports (names confirmed against src/ definitions) ───────────────
from data_generation     import generate, load as load_raw
from feature_engineering import build,    load as load_features
from train_model         import run as run_training
from revenue_simulation  import (simulate, find_optimal, load_scores,
                                  REVENUE_PER_CONVERSION, CONTACT_COST_PER_CUST)

DATA_DIR  = ROOT / "data"
MODEL_DIR = ROOT / "models"

CATEGORIES = [
    "low_ticket_recurring",
    "low_ticket_impulse",
    "mid_ticket_considered",
    "high_ticket_commitment",
    "subscription_model",
]

CAT_LABELS = {
    "low_ticket_recurring":   "Low-Ticket Recurring",
    "low_ticket_impulse":     "Low-Ticket Impulse",
    "mid_ticket_considered":  "Mid-Ticket Considered",
    "high_ticket_commitment": "High-Ticket Commitment",
    "subscription_model":     "Subscription Model",
}

SEGMENTS = ["value_seeker", "impulse_buyer", "researcher", "premium", "subscriber"]

SEG_LABELS = {
    "value_seeker":  "Value Seeker",
    "impulse_buyer": "Impulse Buyer",
    "researcher":    "Researcher",
    "premium":       "Premium",
    "subscriber":    "Subscriber",
}

# ── Colour palette ─────────────────────────────────────────────────────────────
BG       = "#0A0E17"
PANEL    = "#0F1623"
BORDER   = "#1C2333"
BLUE     = "#4D9FFF"
BLUE_DIM = "#1A3A6B"
GREEN    = "#27C97A"
AMBER    = "#F5A623"
TEXT     = "#E2EAF6"
MUTED    = "#5A7089"
GRID     = "#131B28"

CAT_COLORS = ["#4D9FFF", "#27C97A", "#F5A623", "#FF4D6A", "#A78BFA"]
SEG_COLORS = ["#4D9FFF", "#27C97A", "#F5A623", "#FF4D6A", "#A78BFA"]

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASIE · Sales Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── CSS injection ──────────────────────────────────────────────────────────────

def inject_css() -> None:
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'IBM Plex Sans', sans-serif;
        background-color: {BG};
        color: {TEXT};
    }}
    .stApp {{ background-color: {BG}; }}
    #MainMenu, footer, header {{ visibility: hidden; }}

    [data-testid="stSidebar"] {{
        background-color: {PANEL};
        border-right: 1px solid {BORDER};
    }}

    [data-testid="stMetric"] {{
        background: {PANEL};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 18px 20px !important;
    }}
    [data-testid="stMetricLabel"] {{
        font-size: 10px !important;
        font-weight: 700 !important;
        letter-spacing: 0.12em !important;
        text-transform: uppercase !important;
        color: {MUTED} !important;
    }}
    [data-testid="stMetricValue"] {{
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 24px !important;
        font-weight: 600 !important;
        color: {TEXT} !important;
    }}
    [data-testid="stMetricDelta"] {{
        font-size: 11px !important;
        font-family: 'IBM Plex Mono', monospace !important;
    }}

    hr {{ border-color: {BORDER}; }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
        overflow: hidden;
    }}

    .section-hdr {{
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {BLUE};
        border-bottom: 1px solid {BORDER};
        padding-bottom: 10px;
        margin-bottom: 18px;
        margin-top: 30px;
        font-family: 'IBM Plex Mono', monospace;
    }}

    .page-title {{
        font-size: 26px;
        font-weight: 700;
        color: {TEXT};
        letter-spacing: -0.02em;
    }}
    .page-badge {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        background: {BLUE_DIM};
        color: {BLUE};
        padding: 3px 10px;
        border-radius: 3px;
        letter-spacing: 0.08em;
        margin-left: 12px;
    }}
    .page-sub {{
        font-size: 13px;
        color: {MUTED};
        margin-bottom: 24px;
        font-family: 'IBM Plex Mono', monospace;
    }}

    .cmp-table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    .cmp-table th {{
        background:{PANEL}; color:{MUTED};
        font-size:10px; font-weight:700; letter-spacing:0.12em;
        text-transform:uppercase; padding:11px 16px;
        text-align:left; border-bottom:2px solid {BORDER};
        font-family:'IBM Plex Mono',monospace;
    }}
    .cmp-table td {{
        padding:11px 16px; border-bottom:1px solid {BORDER};
        font-family:'IBM Plex Mono',monospace; font-size:13px; color:{TEXT};
    }}
    .cmp-table tr:last-child td {{ border-bottom:none; }}
    .cmp-table .lbl {{ font-family:'IBM Plex Sans',sans-serif !important; font-size:12px; color:{MUTED}; font-weight:600; }}
    .cmp-table .ai  {{ color:{BLUE}; }}
    .cmp-table .up  {{ color:{GREEN}; font-weight:700; }}
    .cmp-table .neu {{ color:{MUTED}; }}

    .opt-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:10px; }}
    .opt-cell {{ background:#091428; border:1px solid {BLUE_DIM}; border-radius:7px; padding:15px 18px; }}
    .opt-lbl  {{ font-size:10px; font-weight:700; letter-spacing:0.11em; text-transform:uppercase; color:#4A7EBB; margin-bottom:7px; font-family:'IBM Plex Mono',monospace; }}
    .opt-val  {{ font-family:'IBM Plex Mono',monospace; font-size:22px; font-weight:600; color:{BLUE}; }}
    .opt-note {{ font-family:'IBM Plex Mono',monospace; font-size:11px; color:{MUTED}; margin-top:6px; }}

    .intel-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .intel-card {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:8px; padding:20px 22px; }}
    .intel-title {{ font-size:10px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase; color:{BLUE}; margin-bottom:10px; font-family:'IBM Plex Mono',monospace; }}
    .intel-body {{ font-size:13px; line-height:1.75; color:{MUTED}; }}
    .intel-body strong {{ color:{TEXT}; }}

    .footer {{
        margin-top: 52px; font-size: 11px; color: {BORDER};
        text-align: center; font-family: 'IBM Plex Mono', monospace;
    }}
    </style>
    """, unsafe_allow_html=True)


# ── Matplotlib dark theme ──────────────────────────────────────────────────────

def _style_ax(fig, ax) -> None:
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ── Chart builders ─────────────────────────────────────────────────────────────

def chart_revenue(r_rev: float, a_rev: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _style_ax(fig, ax)
    for i, (v, c, lbl) in enumerate(
        [(r_rev, MUTED, "Random"), (a_rev, BLUE, "AI Model")]
    ):
        ax.bar(i, v, color=c, width=0.5, alpha=0.85, edgecolor=BG,
               linewidth=1.5, zorder=3)
        ax.text(i, v + max(r_rev, a_rev) * 0.03, f"${v:,.0f}",
                ha="center", fontsize=10, fontweight="600",
                color=TEXT, fontfamily="monospace")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Random", "AI Model"], fontsize=10, color=TEXT)
    ax.set_ylabel("Revenue ($)", fontsize=9)
    ax.set_title("Revenue Comparison", fontsize=11, fontweight="700", pad=12)
    ax.set_ylim(0, max(r_rev, a_rev) * 1.30)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    plt.tight_layout(pad=1.5)
    return fig


def chart_distribution(scores: pd.DataFrame, target_pct: float) -> plt.Figure:
    probs     = scores["acceptance_probability"]
    threshold = float(probs.quantile(1 - target_pct))
    fig, ax   = plt.subplots(figsize=(4.2, 3.2))
    _style_ax(fig, ax)
    n, bins, patches = ax.hist(probs, bins=44, color=BLUE, alpha=0.65,
                               edgecolor=BG, linewidth=0.3, zorder=3)
    for patch, left in zip(patches, bins[:-1]):
        if left >= threshold:
            patch.set_facecolor(BLUE); patch.set_alpha(0.9)
        else:
            patch.set_facecolor(MUTED); patch.set_alpha(0.45)
    ax.axvline(threshold, color=AMBER, linewidth=1.8, linestyle="--",
               zorder=5, label=f"Threshold  {threshold:.2f}")
    ax.set_xlabel("Predicted Probability", fontsize=9)
    ax.set_ylabel("Customers", fontsize=9)
    ax.set_title("Score Distribution", fontsize=11, fontweight="700", pad=12)
    ax.legend(fontsize=9, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    plt.tight_layout(pad=1.5)
    return fig


def chart_profit_curve(scores: pd.DataFrame, rev: float,
                        cost: float, cur_pct: float) -> plt.Figure:
    sorted_s = scores.sort_values("acceptance_probability", ascending=False)
    n_total  = len(scores)
    pcts     = np.arange(0.01, 1.01, 0.01)
    ai_p, rnd_p = [], []
    rng = np.random.default_rng(42)
    for pct in pcts:
        n = max(1, int(n_total * pct))
        c = n * cost
        ai_p.append(int(sorted_s.head(n)["target"].sum()) * rev - c)
        idx = rng.choice(n_total, size=n, replace=False)
        rnd_p.append(int(scores.iloc[idx]["target"].sum()) * rev - c)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _style_ax(fig, ax)
    ax.fill_between(pcts * 100, ai_p, alpha=0.12, color=BLUE)
    ax.plot(pcts * 100, ai_p,  color=BLUE,  linewidth=2.0, label="AI", zorder=4)
    ax.plot(pcts * 100, rnd_p, color=MUTED, linewidth=1.4,
            linestyle="--", label="Random", zorder=3, alpha=0.8)
    ax.axvline(cur_pct * 100, color=AMBER, linewidth=1.5,
               linestyle=":", label=f"Current {cur_pct:.0%}", zorder=5)
    ax.axhline(0, color=BORDER, linewidth=1.0, zorder=2)
    ax.set_xlabel("Targeting %", fontsize=9)
    ax.set_ylabel("Profit ($)", fontsize=9)
    ax.set_title("Profit vs Targeting Threshold", fontsize=11, fontweight="700", pad=12)
    ax.legend(fontsize=9, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    plt.tight_layout(pad=1.5)
    return fig


def chart_category_mix(scores: pd.DataFrame,
                        features_df: pd.DataFrame) -> plt.Figure | None:
    """
    Conversion rate by dominant behaviour category.
    Defensive: returns None if affinity columns are missing (stale data).
    """
    if features_df is None:
        return None
    aff_cols = [f"affinity_{c}" for c in CATEGORIES
                if f"affinity_{c}" in features_df.columns]
    if not aff_cols:
        return None

    merged = scores.merge(
        features_df[["customer_id"] + aff_cols],
        on="customer_id", how="left"
    )
    merged["dominant_cat"] = (
        merged[aff_cols].idxmax(axis=1)
        .str.replace("affinity_", "", regex=False)
    )
    conv_rates = (
        merged.groupby("dominant_cat")["target"]
        .mean()
        .reindex(CATEGORIES)
        .fillna(0)
    )
    labels = [CAT_LABELS.get(c, c) for c in conv_rates.index]

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    _style_ax(fig, ax)
    bars = ax.barh(labels, conv_rates.values * 100,
                   color=CAT_COLORS, alpha=0.85, edgecolor=BG, linewidth=1)
    for bar, v in zip(bars, conv_rates.values * 100):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=9,
                color=TEXT, fontfamily="monospace")
    ax.set_xlabel("Conversion Rate (%)", fontsize=9)
    ax.set_title("Conversion by Behaviour Category", fontsize=11, fontweight="700", pad=12)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    plt.tight_layout(pad=1.5)
    return fig


def chart_segment_mix(scores: pd.DataFrame,
                       customers_df: pd.DataFrame) -> plt.Figure | None:
    """Conversion rate by customer segment archetype."""
    if customers_df is None:
        return None
    seg_col = "segment" if "segment" in customers_df.columns else None
    if seg_col is None:
        return None

    merged = scores.merge(customers_df[["customer_id", "segment"]],
                          on="customer_id", how="left")
    conv_rates = (
        merged.groupby("segment")["target"]
        .mean()
        .reindex(SEGMENTS)
        .fillna(0)
    )
    labels = [SEG_LABELS.get(s, s) for s in conv_rates.index]

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    _style_ax(fig, ax)
    bars = ax.barh(labels, conv_rates.values * 100,
                   color=SEG_COLORS, alpha=0.85, edgecolor=BG, linewidth=1)
    for bar, v in zip(bars, conv_rates.values * 100):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=9,
                color=TEXT, fontfamily="monospace")
    ax.set_xlabel("Conversion Rate (%)", fontsize=9)
    ax.set_title("Conversion by Customer Segment", fontsize=11, fontweight="700", pad=12)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    plt.tight_layout(pad=1.5)
    return fig


# ── HTML component renderers ───────────────────────────────────────────────────

def render_kpis(result, contact_cost: float) -> None:
    camp_cost = result.n_targeted * contact_cost
    a_roi     = (result.ai_profit / camp_cost * 100) if camp_cost > 0 else 0
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Customers Targeted", f"{result.n_targeted:,}")
    c2.metric("AI Revenue",         f"${result.ai_revenue:,.0f}",
              delta=f"+${result.ai_revenue - result.random_revenue:,.0f}")
    c3.metric("Random Revenue",     f"${result.random_revenue:,.0f}")
    c4.metric("AI Profit",          f"${result.ai_profit:,.0f}",
              delta=f"+${result.ai_profit - result.random_profit:,.0f}")
    c5.metric("Revenue Uplift",     f"{result.uplift_pct:+.1f}%")
    c6.metric("ROI (AI)",           f"{a_roi:.1f}%")


def render_optimal(opt: dict) -> None:
    be = f"{opt['breakeven_pct']:.0%}" if opt["breakeven_pct"] else "N/A"
    st.markdown(f"""
    <div class="section-hdr">◈ Optimal Campaign Configuration</div>
    <div class="opt-grid">
      <div class="opt-cell">
        <div class="opt-lbl">Optimal Target %</div>
        <div class="opt-val">{opt['optimal_pct']:.0%}</div>
      </div>
      <div class="opt-cell">
        <div class="opt-lbl">Max Profit</div>
        <div class="opt-val">${opt['max_profit']:,.0f}</div>
      </div>
      <div class="opt-cell">
        <div class="opt-lbl">Conversions at Optimal</div>
        <div class="opt-val">{opt['conversions_at_optimal']:,}</div>
      </div>
      <div class="opt-cell">
        <div class="opt-lbl">ROI at Optimal</div>
        <div class="opt-val">{opt['roi_at_optimal']:.1f}%</div>
      </div>
    </div>
    <div class="opt-note">⬡ Break-even at {be} targeting threshold</div>
    """, unsafe_allow_html=True)


def render_strategy_table(result, contact_cost: float) -> None:
    camp  = result.n_targeted * contact_cost
    r_roi = (result.random_profit / camp * 100) if camp > 0 else 0
    a_roi = (result.ai_profit     / camp * 100) if camp > 0 else 0
    rows  = [
        ("Customers Targeted",  f"{result.n_targeted:,}",
         f"{result.n_targeted:,}", "—"),
        ("Conversions",         f"{result.random_conversions:,}",
         f"{result.ai_conversions:,}",
         f"+{result.ai_conversions - result.random_conversions:,}"),
        ("Conversion Rate",     f"{result.random_conversion_rate:.2%}",
         f"{result.ai_conversion_rate:.2%}",
         f"+{(result.ai_conversion_rate - result.random_conversion_rate)*100:.1f}pp"),
        ("Total Revenue",       f"${result.random_revenue:,.0f}",
         f"${result.ai_revenue:,.0f}",
         f"+${result.ai_revenue - result.random_revenue:,.0f}"),
        ("Campaign Cost",       f"${camp:,.0f}", f"${camp:,.0f}", "—"),
        ("Profit",              f"${result.random_profit:,.0f}",
         f"${result.ai_profit:,.0f}",
         f"+${result.ai_profit - result.random_profit:,.0f}"),
        ("ROI",                 f"{r_roi:.1f}%", f"{a_roi:.1f}%",
         f"+{a_roi - r_roi:.1f}pp"),
        ("Rev / Customer",
         f"${result.random_revenue / result.n_targeted:.2f}",
         f"${result.ai_revenue / result.n_targeted:.2f}",
         f"+${(result.ai_revenue - result.random_revenue) / result.n_targeted:.2f}"),
    ]
    tbody = "".join(
        f"<tr><td class='lbl'>{lbl}</td><td>{a}</td>"
        f"<td class='ai'>{b}</td>"
        f"<td class='{'up' if u != '—' else 'neu'}'>{u}</td></tr>"
        for lbl, a, b, u in rows
    )
    st.markdown(f"""
    <div class="section-hdr">Strategy Comparison</div>
    <table class="cmp-table">
      <thead>
        <tr>
          <th>Metric</th>
          <th>Scenario A · Random</th>
          <th>Scenario B · AI Model</th>
          <th>Uplift</th>
        </tr>
      </thead>
      <tbody>{tbody}</tbody>
    </table>
    """, unsafe_allow_html=True)


def render_priority_table(scores: pd.DataFrame, target_pct: float,
                           rev_per_conv: float, n: int = 30) -> None:
    """
    Top-N customer priority list using native st.dataframe.
    ProgressColumn renders the score bar — no HTML rendering issues.
    """
    threshold = float(scores["acceptance_probability"].quantile(1 - target_pct))
    top       = scores.nlargest(n, "acceptance_probability").reset_index(drop=True)
    display   = pd.DataFrame({
        "Customer ID":    top["customer_id"],
        "Probability":    top["acceptance_probability"].round(4),
        "Score (0-100)":  (top["acceptance_probability"] * 100).round(1),
        "Action":         top["acceptance_probability"].apply(
                              lambda p: "Priority Contact" if p >= threshold
                              else "Standard"),
        "Exp. Value ($)": (top["acceptance_probability"] * rev_per_conv).round(2),
        "Outcome":        top["target"].map({1: "Converted", 0: "Did not"}),
    })
    st.markdown('<div class="section-hdr">Customer Prioritisation</div>',
                unsafe_allow_html=True)
    st.dataframe(
        display, use_container_width=True, hide_index=True, height=600,
        column_config={
            "Customer ID":    st.column_config.TextColumn("Customer ID", width="small"),
            "Probability":    st.column_config.NumberColumn("Probability",
                                  format="%.4f", width="small"),
            "Score (0-100)":  st.column_config.ProgressColumn("Conv. Score",
                                  min_value=0, max_value=100,
                                  format="%.1f", width="medium"),
            "Action":         st.column_config.TextColumn("Action", width="medium"),
            "Exp. Value ($)": st.column_config.NumberColumn("Exp. Value",
                                  format="$%.2f", width="small"),
            "Outcome":        st.column_config.TextColumn("Outcome", width="small"),
        },
    )


def render_intel(result, rev_per_conv: float,
                 contact_cost: float, opt: dict) -> None:
    camp  = result.n_targeted * contact_cost
    a_roi = (result.ai_profit  / camp * 100) if camp > 0 else 0
    r_roi = (result.random_profit / camp * 100) if camp > 0 else 0
    st.markdown(f"""
    <div class="section-hdr">◈ Business Intelligence Summary</div>
    <div class="intel-grid">
      <div class="intel-card">
        <div class="intel-title">Revenue Uplift</div>
        <div class="intel-body">
          Targeting the model-ranked top <strong>{result.target_pct:.0%}</strong> generates
          <strong>${result.ai_revenue - result.random_revenue:,.0f} more revenue
          ({result.uplift_pct:+.1f}%)</strong> from exactly the same number of contacts.
          The model ranks customers by predicted acceptance probability across all five
          behaviour types — identifying high-intent buyers before any campaign spend is committed.
        </div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Behaviour-Based Targeting</div>
        <div class="intel-body">
          Categories are defined by <strong>purchase behaviour, not product names</strong>.
          A high-ticket commitment customer behaves identically whether they are buying a
          car loan, enterprise software, or premium insurance. This makes ASIE deployable
          across any industry without retraining the category logic.
        </div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Profit Optimisation</div>
        <div class="intel-body">
          Revenue is not the goal — profit is. At <strong>${contact_cost:.0f}/contact</strong>,
          the optimal targeting size is <strong>{opt['optimal_pct']:.0%}</strong>, generating
          a maximum profit of <strong>${opt['max_profit']:,.0f}</strong>. Targeting beyond
          this point costs more in outreach than additional conversions return.
        </div>
      </div>
      <div class="intel-card">
        <div class="intel-title">ROI Explained</div>
        <div class="intel-body">
          The AI campaign returns <strong>{a_roi:.1f}% ROI</strong> versus {r_roi:.1f}%
          for random targeting. For every $1 spent on outreach, the model-driven approach
          returns <strong>${a_roi/100:.2f}</strong>. This is the number finance teams use
          to justify ML investment decisions.
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── Data pipeline (cached) ─────────────────────────────────────────────────────

@st.cache_data(show_spinner="Running ML pipeline — ~30s on first run…")
def get_all():
    """
    Load or build the full pipeline.
    Auto-detects stale features.csv (missing new affinity columns) and rebuilds.
    """
    scores_p    = DATA_DIR / "customer_scores.csv"
    features_p  = DATA_DIR / "features.csv"
    customers_p = DATA_DIR / "customers.csv"

    if scores_p.exists() and features_p.exists() and customers_p.exists():
        scores_df    = pd.read_csv(scores_p)
        features_df  = pd.read_csv(features_p)
        customers_df = pd.read_csv(customers_p)

        # Stale-data detection: new affinity columns must exist
        if "affinity_low_ticket_recurring" not in features_df.columns:
            for p in [scores_p, features_p, customers_p]:
                p.unlink(missing_ok=True)
            (MODEL_DIR / "xgb_model.pkl").unlink(missing_ok=True)
            # Fall through to rebuild below
        else:
            return scores_df, features_df, customers_df

    # Build from scratch
    try:
        customers, transactions = load_raw(DATA_DIR)
    except FileNotFoundError:
        customers, transactions = generate(save_files=True)

    try:
        features_df = load_features(DATA_DIR)
        if "affinity_low_ticket_recurring" not in features_df.columns:
            raise ValueError("Stale features")
    except (FileNotFoundError, ValueError):
        features_df = build(customers, transactions, save_file=True)

    _, scores_df = run_training()
    customers_df = pd.read_csv(DATA_DIR / "customers.csv")
    return scores_df, features_df, customers_df


# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    inject_css()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="font-family:'IBM Plex Mono',monospace;font-size:18px;
                    font-weight:700;color:{BLUE};margin-bottom:2px;">ASIE</div>
        <div style="font-size:11px;color:{MUTED};margin-bottom:22px;
                    font-family:'IBM Plex Mono',monospace;">
            Adaptive Sales Intelligence
        </div>
        """, unsafe_allow_html=True)

        target_pct = st.slider(
            "Targeting Percentage", 5, 60, 30, 5, format="%d%%",
            help="% of customers to include in this campaign"
        ) / 100

        rev_per_conv = float(st.number_input(
            "Revenue per Conversion ($)", min_value=10,
            max_value=500, value=50, step=10))

        contact_cost = float(st.number_input(
            "Contact Cost per Customer ($)", min_value=1,
            max_value=50, value=5, step=1))

        st.markdown("---")
        st.markdown(f"""
        <div style="font-size:11px;color:{MUTED};line-height:2.0;
                    font-family:'IBM Plex Mono',monospace;">
          <span style="color:{TEXT};font-weight:600;">Behaviour Categories</span><br>
          🔵 Low-Ticket Recurring<br>
          🟢 Low-Ticket Impulse<br>
          🟡 Mid-Ticket Considered<br>
          🔴 High-Ticket Commitment<br>
          🟣 Subscription Model<br><br>
          <span style="color:{TEXT};font-weight:600;">Customer Segments</span><br>
          Value Seeker &nbsp;·&nbsp; Impulse Buyer<br>
          Researcher &nbsp;·&nbsp; Premium &nbsp;·&nbsp; Subscriber
        </div>
        """, unsafe_allow_html=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    try:
        scores, features_df, customers_df = get_all()
    except Exception as e:
        st.error(f"**Pipeline error:** {e}")
        st.info("Run `python run_pipeline.py` from the project root to build data first.")
        return

    result = simulate(
        target_pct=target_pct,
        revenue_per_conversion=rev_per_conv,
        contact_cost=contact_cost,
        data_dir=DATA_DIR,
    )
    opt = find_optimal(
        revenue_per_conversion=rev_per_conv,
        contact_cost=contact_cost,
        data_dir=DATA_DIR,
    )

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="display:flex;align-items:baseline;gap:14px;margin-bottom:6px;">
      <span class="page-title">ASIE Platform</span>
      <span class="page-badge">BEHAVIOUR-BASED TARGETING</span>
    </div>
    <div class="page-sub">
      Industry-Agnostic Sales Intelligence &nbsp;·&nbsp;
      {target_pct:.0%} Target &nbsp;·&nbsp;
      {len(scores):,} customers analysed
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs ──────────────────────────────────────────────────────────────────
    render_kpis(result, contact_cost)
    render_optimal(opt)

    # ── Charts: Revenue / Distribution / Profit ────────────────────────────────
    st.markdown('<div class="section-hdr">Visual Analysis</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.pyplot(chart_revenue(result.random_revenue, result.ai_revenue),
                  use_container_width=True)
    with c2:
        st.pyplot(chart_distribution(scores, target_pct),
                  use_container_width=True)
    with c3:
        st.pyplot(chart_profit_curve(scores, rev_per_conv,
                                     contact_cost, target_pct),
                  use_container_width=True)

    # ── Charts: Category & Segment breakdown ──────────────────────────────────
    cat_fig = chart_category_mix(scores, features_df)
    seg_fig = chart_segment_mix(scores, customers_df)
    if cat_fig or seg_fig:
        st.markdown('<div class="section-hdr">Behaviour Breakdown</div>',
                    unsafe_allow_html=True)
        cb1, cb2 = st.columns(2)
        if cat_fig:
            with cb1:
                st.pyplot(cat_fig, use_container_width=True)
        if seg_fig:
            with cb2:
                st.pyplot(seg_fig, use_container_width=True)

    # ── Strategy table ────────────────────────────────────────────────────────
    render_strategy_table(result, contact_cost)

    # ── Priority table ────────────────────────────────────────────────────────
    render_priority_table(scores, target_pct, rev_per_conv)

    # ── Intelligence summary ──────────────────────────────────────────────────
    render_intel(result, rev_per_conv, contact_cost, opt)

    st.markdown(f"""
    <div class="footer">
      ASIE &nbsp;·&nbsp; XGBoost + Streamlit
      &nbsp;·&nbsp; Behaviour-based targeting
      &nbsp;·&nbsp; Synthetic data for demonstration
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
