"""
feature_engineering.py
=======================
Builds a single customer-level feature matrix from raw transaction data.

Features created:
  RFM              — recency, frequency, monetary value
  Avg ticket size  — mean transaction amount
  Spending volatility — std dev of transaction amounts
  Total transactions  — raw transaction count
  Category affinity   — share of spend per behaviour type (5 columns)
  Promo behaviour  — promos_shown, promo_response_rate
  Segment dummies  — one-hot for 5 customer archetypes
  Income level     — ordinal 1–5

Output: one row per customer, saved to data/features.csv

Author: ASIE Project
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CATEGORIES = [
    "low_ticket_recurring",
    "low_ticket_impulse",
    "mid_ticket_considered",
    "high_ticket_commitment",
    "subscription_model",
]

SEGMENTS = ["value_seeker", "impulse_buyer", "researcher", "premium", "subscriber"]


# ── Individual feature builders ────────────────────────────────────────────────

def build_rfm(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RFM (Recency, Frequency, Monetary) per customer.

    - recency  : last month in which a transaction occurred
    - frequency: total number of transactions
    - monetary : total spend
    """
    return txns.groupby("customer_id").agg(
        recency   = ("month",  "max"),
        frequency = ("amount", "count"),
        monetary  = ("amount", "sum"),
    ).reset_index()


def build_avg_ticket(txns: pd.DataFrame) -> pd.DataFrame:
    """Average transaction amount per customer."""
    agg = txns.groupby("customer_id")["amount"].mean().reset_index()
    agg.columns = ["customer_id", "avg_ticket_size"]
    return agg


def build_volatility(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Spending volatility (std dev of transaction amounts).
    Customers with erratic spend are harder to convert — used as a model signal.
    """
    v = txns.groupby("customer_id")["amount"].std().reset_index()
    v.columns = ["customer_id", "spending_volatility"]
    v["spending_volatility"] = v["spending_volatility"].fillna(0.0)
    return v


def build_total_transactions(txns: pd.DataFrame) -> pd.DataFrame:
    """Total number of transactions per customer (raw count)."""
    t = txns.groupby("customer_id").size().reset_index(name="total_transactions")
    return t


def build_category_affinity(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Transaction-derived category affinity: share of transactions per behaviour type.
    Normalised to sum to 1 per customer. Handles missing categories gracefully.
    """
    counts = (
        txns.groupby(["customer_id", "category"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for cat in CATEGORIES:
        if cat not in counts.columns:
            counts[cat] = 0

    total = counts[CATEGORIES].sum(axis=1).replace(0, 1)
    for cat in CATEGORIES:
        counts[f"affinity_{cat}"] = counts[cat] / total

    return counts[["customer_id"] + [f"affinity_{cat}" for cat in CATEGORIES]]


def build_promo_features(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Promotion exposure and response behaviour per customer.

    - promos_shown       : number of promotions the customer was shown
    - promo_response_rate: fraction of shown promos that were accepted
    """
    shown = txns[txns["promo_shown"] == 1]
    stats = shown.groupby("customer_id").agg(
        promos_shown    = ("promo_shown",    "count"),
        promos_accepted = ("promo_accepted", "sum"),
    ).reset_index()
    stats["promo_response_rate"] = stats["promos_accepted"] / stats["promos_shown"]
    return stats[["customer_id", "promos_shown", "promo_response_rate"]]


def build_segment_dummies(customers: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode the customer segment archetype.
    These capture non-linear segment effects the model can learn directly.
    """
    seg = customers[["customer_id", "segment"]].copy()
    for s in SEGMENTS:
        seg[f"seg_{s}"] = (seg["segment"] == s).astype(int)
    return seg.drop(columns=["segment"])


def build_target(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Binary target: did the customer accept at least one promotion?
    (1 = yes, 0 = never accepted any shown promotion)
    """
    t = txns.groupby("customer_id")["promo_accepted"].max().reset_index()
    t.columns = ["customer_id", "target"]
    return t


# ── Master build function ──────────────────────────────────────────────────────

def build(customers: pd.DataFrame, txns: pd.DataFrame,
          save_file: bool = True) -> pd.DataFrame:
    """
    Assemble the full feature matrix by merging all feature groups.

    Args:
        customers  : raw customer profiles DataFrame
        txns       : raw transaction records DataFrame
        save_file  : if True, persist to data/features.csv

    Returns:
        feature_matrix (pd.DataFrame) — one row per customer
    """
    print("[features] Building feature matrix...")

    fm = (
        build_rfm(txns)
        .merge(build_avg_ticket(txns),          on="customer_id", how="left")
        .merge(build_volatility(txns),           on="customer_id", how="left")
        .merge(build_total_transactions(txns),   on="customer_id", how="left")
        .merge(build_category_affinity(txns),    on="customer_id", how="left")
        .merge(build_promo_features(txns),       on="customer_id", how="left")
        .merge(build_segment_dummies(customers), on="customer_id", how="left")
        .merge(customers[["customer_id", "income_level"]], on="customer_id", how="left")
        .merge(build_target(txns),               on="customer_id", how="left")
    )

    fm["promos_shown"]        = fm["promos_shown"].fillna(0)
    fm["promo_response_rate"] = fm["promo_response_rate"].fillna(0.0)

    print(f"[features] Shape    : {fm.shape}")
    print(f"[features] Target=1 : {fm['target'].sum():.0f} ({fm['target'].mean():.1%})")

    if save_file:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        fm.to_csv(DATA_DIR / "features.csv", index=False)
        print(f"[features] Saved    → {DATA_DIR / 'features.csv'}")

    return fm


# ── I/O helper ─────────────────────────────────────────────────────────────────

def load(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load features.csv from disk."""
    p = data_dir / "features.csv"
    if not p.exists():
        raise FileNotFoundError(f"features.csv not found at {p}. Run feature_engineering.py first.")
    return pd.read_csv(p)


if __name__ == "__main__":
    from data_generation import load as load_raw, generate
    try:
        c, t = load_raw()
    except FileNotFoundError:
        c, t = generate()
    build(c, t)
