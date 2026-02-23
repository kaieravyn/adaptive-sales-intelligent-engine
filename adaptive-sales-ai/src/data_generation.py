"""
data_generation.py
==================
Simulates 5,000 customers and 6 months of transaction history for the
Adaptive Sales Intelligence Engine (ASIE).

Product categories are behaviour-based and industry-agnostic:
  low_ticket_recurring   — frequent, low-cost repeat purchases
  low_ticket_impulse     — unplanned, add-on or accessory purchases
  mid_ticket_considered  — evaluated, moderate-cost decisions
  high_ticket_commitment — long-decision, high-cost commitments
  subscription_model     — recurring subscription-based services

Promotion acceptance follows structured behavioural logic:
  - Higher category affinity  → higher base probability
  - Higher purchase frequency → loyalty uplift
  - High spending volatility  → reduced reliability signal (lower p)
  - Low income + high-ticket  → hard penalty
  - Subscriber segment        → boost on subscription products
  - Realistic Gaussian noise keeps data from being perfectly separable

Author: ASIE Project
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────
SEED        = 42
N_CUSTOMERS = 5_000
N_MONTHS    = 6
DATA_DIR    = Path(__file__).resolve().parent.parent / "data"

CATEGORIES = [
    "low_ticket_recurring",
    "low_ticket_impulse",
    "mid_ticket_considered",
    "high_ticket_commitment",
    "subscription_model",
]

# Realistic transaction amount ranges per behaviour type
AMOUNT_RANGES = {
    "low_ticket_recurring":   (3,   25),
    "low_ticket_impulse":     (5,   40),
    "mid_ticket_considered":  (80,  400),
    "high_ticket_commitment": (500, 5_000),
    "subscription_model":     (10,  80),
}

# Customer archetypes — drive purchase patterns and affinity
SEGMENTS = ["value_seeker", "impulse_buyer", "researcher", "premium", "subscriber"]

# Each segment has a natural primary category
SEGMENT_TO_CAT = {
    "value_seeker":  "low_ticket_recurring",
    "impulse_buyer": "low_ticket_impulse",
    "researcher":    "mid_ticket_considered",
    "premium":       "high_ticket_commitment",
    "subscriber":    "subscription_model",
}

np.random.seed(SEED)


# ── Customer simulation ────────────────────────────────────────────────────────

def simulate_customers(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """
    Generate base customer profiles.

    Returns a DataFrame with one row per customer containing:
      customer_id   — unique identifier
      income_level  — ordinal scale 1 (low) to 5 (high)
      age           — integer, clipped to 18–75
      segment       — behavioural archetype
      primary_cat   — category with highest natural affinity
      affinity_*    — float [0, 1] per behaviour category
    """
    ids     = [f"CUST_{i:05d}" for i in range(1, n + 1)]
    income  = np.random.choice([1, 2, 3, 4, 5], size=n,
                               p=[0.15, 0.25, 0.30, 0.20, 0.10])
    age     = np.clip(np.random.normal(38, 12, n).astype(int), 18, 75)
    segment = np.random.choice(SEGMENTS, size=n,
                               p=[0.25, 0.20, 0.20, 0.20, 0.15])
    primary_cat = np.array([SEGMENT_TO_CAT[s] for s in segment])

    df = pd.DataFrame({
        "customer_id":  ids,
        "income_level": income,
        "age":          age,
        "segment":      segment,
        "primary_cat":  primary_cat,
    })

    for cat in CATEGORIES:
        base = np.where(df["primary_cat"] == cat, 0.65, 0.12).astype(float)

        # Income modifies high-ticket affinity meaningfully
        if cat == "high_ticket_commitment":
            base += np.where(df["income_level"] >= 3,  0.15, -0.08)

        # Slight subscription boost for mid-to-high income
        if cat == "subscription_model":
            base += np.where(df["income_level"] >= 2, 0.05, 0.0)

        noise = np.random.uniform(-0.06, 0.14, n)
        df[f"affinity_{cat}"] = np.clip(base + noise, 0.0, 1.0)

    return df


# ── Transaction simulation ─────────────────────────────────────────────────────

def simulate_transactions(customers: pd.DataFrame) -> pd.DataFrame:
    """
    Generate transaction records for every customer.

    Acceptance probability rules (structured, not random):
      1. Base probability = affinity × 0.60
      2. Frequency uplift: loyalty increases response over time
      3. Volatility penalty: erratic spenders are harder to convert
      4. Low-income penalty for high_ticket_commitment
      5. Impulse buyers penalised on mid_ticket_considered
      6. Subscriber segment gets a boost on subscription_model
      7. Gaussian noise (σ=0.07) prevents perfect separability

    Returns a DataFrame with one row per transaction.
    """
    records = []

    for _, c in customers.iterrows():
        income     = c["income_level"]
        segment    = c["segment"]
        affinities = np.array([c[f"affinity_{cat}"] for cat in CATEGORIES])
        probs      = affinities / affinities.sum()

        # Higher income → more transactions on average
        n_txns = max(1, np.random.poisson(lam=3 + 0.4 * income) * N_MONTHS)

        # Per-customer volatility (used in acceptance penalty below)
        amounts_preview = [
            float(np.random.uniform(*AMOUNT_RANGES[np.random.choice(CATEGORIES, p=probs)]))
            for _ in range(min(n_txns, 20))
        ]
        cust_volatility = float(np.std(amounts_preview)) if len(amounts_preview) > 1 else 0.0

        for idx in range(n_txns):
            cat         = np.random.choice(CATEGORIES, p=probs)
            lo, hi      = AMOUNT_RANGES[cat]
            amount      = round(float(np.random.uniform(lo, hi)), 2)
            promo_shown = int(np.random.rand() < 0.40)

            # ── Structured acceptance probability ────────────────────────────
            p = c[f"affinity_{cat}"] * 0.60

            # Loyalty uplift: the more purchases, the more responsive
            p += min(idx / max(n_txns, 1), 0.30) * 0.15

            # Volatility penalty: erratic spenders are less predictable
            if cust_volatility > 200:
                p *= 0.80

            # Low income is a hard barrier for high-commitment products
            if cat == "high_ticket_commitment" and income <= 2:
                p *= 0.30

            # Impulse buyers skip research phase — lower mid-ticket interest
            if cat == "mid_ticket_considered" and segment == "impulse_buyer":
                p *= 0.70

            # Subscribers are predisposed to recurring services
            if cat == "subscription_model" and segment == "subscriber":
                p = min(p + 0.15, 1.0)

            # Add realistic noise
            p = float(np.clip(p + np.random.normal(0, 0.07), 0.0, 1.0))

            promo_accepted = int(promo_shown and np.random.rand() < p)

            records.append({
                "customer_id":    c["customer_id"],
                "month":          (idx % N_MONTHS) + 1,
                "category":       cat,
                "amount":         amount,
                "promo_shown":    promo_shown,
                "promo_accepted": promo_accepted,
            })

    return pd.DataFrame(records)


# ── I/O helpers ────────────────────────────────────────────────────────────────

def save(customers: pd.DataFrame, transactions: pd.DataFrame,
         out: Path = DATA_DIR) -> None:
    """Persist both DataFrames to CSV."""
    out.mkdir(parents=True, exist_ok=True)
    customers.to_csv(out / "customers.csv", index=False)
    transactions.to_csv(out / "transactions.csv", index=False)
    print(f"[data] {len(customers):,} customers | {len(transactions):,} transactions → {out}")


def load(data_dir: Path = DATA_DIR):
    """Load previously generated CSVs. Raises FileNotFoundError if missing."""
    return (
        pd.read_csv(data_dir / "customers.csv"),
        pd.read_csv(data_dir / "transactions.csv"),
    )


# ── Pipeline entry point ───────────────────────────────────────────────────────

def generate(save_files: bool = True):
    """
    Run the full data generation pipeline.

    Returns:
        customers    (pd.DataFrame) — 5,000 customer profiles
        transactions (pd.DataFrame) — all transaction records
    """
    print("[data] Simulating customers...")
    customers = simulate_customers()

    print("[data] Simulating transactions (this takes ~30s)...")
    transactions = simulate_transactions(customers)

    rate    = transactions[transactions.promo_shown == 1].promo_accepted.mean()
    seg_dist = customers["segment"].value_counts().to_dict()
    print(f"[data] Overall promo acceptance rate : {rate:.2%}")
    print(f"[data] Segment distribution          : {seg_dist}")

    if save_files:
        save(customers, transactions)

    return customers, transactions


if __name__ == "__main__":
    generate()
