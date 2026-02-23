"""
revenue_simulation.py
=====================
Simulates and compares two customer targeting strategies:

  Scenario A — Random Targeting:
      Select N% of customers at random (business-as-usual baseline).

  Scenario B — AI Targeting:
      Select the top N% of customers ranked by XGBoost acceptance probability.

Business assumptions:
  - Each accepted promotion = $50 revenue (configurable)
  - Each contacted customer costs $5 (configurable)
  - Same number of customers contacted in both scenarios

Outputs:
  - SimResult dataclass with revenue, profit, uplift, conversion metrics
  - find_optimal() sweeps all thresholds to find max-profit targeting %

Author: ASIE Project
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path

DATA_DIR               = Path(__file__).resolve().parent.parent / "data"
REVENUE_PER_CONVERSION = 50.0
CONTACT_COST_PER_CUST  = 5.0


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class SimResult:
    """Structured output from a single simulation run."""
    target_pct:             float
    n_targeted:             int
    random_conversions:     int
    ai_conversions:         int
    random_revenue:         float
    ai_revenue:             float
    random_profit:          float
    ai_profit:              float
    uplift_pct:             float
    random_conversion_rate: float
    ai_conversion_rate:     float


# ── I/O helper ─────────────────────────────────────────────────────────────────

def load_scores(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Load customer scores produced by train_model.py.
    Raises FileNotFoundError if customer_scores.csv does not exist.
    """
    p = data_dir / "customer_scores.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"customer_scores.csv not found at {p}. "
            "Run train_model.py first."
        )
    return pd.read_csv(p)


# ── Simulation ─────────────────────────────────────────────────────────────────

def simulate(
    target_pct:             float = 0.30,
    revenue_per_conversion: float = REVENUE_PER_CONVERSION,
    contact_cost:           float = CONTACT_COST_PER_CUST,
    data_dir:               Path  = DATA_DIR,
    random_state:           int   = 42,
) -> SimResult:
    """
    Run the A/B revenue simulation for a given targeting percentage.

    Args:
        target_pct             : fraction of customers to target (e.g. 0.30)
        revenue_per_conversion : revenue earned per accepted promotion ($)
        contact_cost           : cost to contact each targeted customer ($)
        data_dir               : directory containing customer_scores.csv
        random_state           : seed for random scenario reproducibility

    Returns:
        SimResult dataclass containing all revenue, profit, and uplift metrics
    """
    scores        = load_scores(data_dir)
    n_total       = len(scores)
    n_target      = max(1, int(n_total * target_pct))
    campaign_cost = n_target * contact_cost

    # ── Scenario A: Random targeting ─────────────────────────────────────────
    random_group       = scores.sample(n=n_target, random_state=random_state)
    random_conversions = int(random_group["target"].sum())
    random_revenue     = random_conversions * revenue_per_conversion
    random_profit      = random_revenue - campaign_cost
    random_rate        = random_conversions / n_target

    # ── Scenario B: AI targeting (top N% by predicted probability) ───────────
    ai_group       = scores.nlargest(n_target, "acceptance_probability")
    ai_conversions = int(ai_group["target"].sum())
    ai_revenue     = ai_conversions * revenue_per_conversion
    ai_profit      = ai_revenue - campaign_cost
    ai_rate        = ai_conversions / n_target

    uplift = (
        (ai_revenue - random_revenue) / random_revenue * 100
        if random_revenue > 0 else 0.0
    )

    result = SimResult(
        target_pct             = target_pct,
        n_targeted             = n_target,
        random_conversions     = random_conversions,
        ai_conversions         = ai_conversions,
        random_revenue         = random_revenue,
        ai_revenue             = ai_revenue,
        random_profit          = random_profit,
        ai_profit              = ai_profit,
        uplift_pct             = uplift,
        random_conversion_rate = random_rate,
        ai_conversion_rate     = ai_rate,
    )

    print(f"\n{'='*50}")
    print(f"  Targeting     : {target_pct:.0%} ({n_target:,} customers)")
    print(f"  Scenario A    : {random_conversions:,} conv | "
          f"${random_revenue:,.0f} rev | ${random_profit:,.0f} profit")
    print(f"  Scenario B    : {ai_conversions:,} conv | "
          f"${ai_revenue:,.0f} rev | ${ai_profit:,.0f} profit")
    print(f"  Revenue Uplift: {uplift:+.1f}%")
    print(f"{'='*50}\n")

    return result


# ── Optimisation sweep ─────────────────────────────────────────────────────────

def find_optimal(
    revenue_per_conversion: float = REVENUE_PER_CONVERSION,
    contact_cost:           float = CONTACT_COST_PER_CUST,
    data_dir:               Path  = DATA_DIR,
) -> dict:
    """
    Sweep all targeting thresholds from 1% to 100% and find the one
    that maximises AI-targeting profit.

    Returns a dict with:
      optimal_pct            — targeting % that maximises profit
      max_profit             — maximum achievable profit ($)
      conversions_at_optimal — number of conversions at optimal threshold
      roi_at_optimal         — ROI (%) at optimal threshold
      breakeven_pct          — lowest targeting % at which profit ≥ 0
    """
    scores        = load_scores(data_dir)
    sorted_scores = scores.sort_values("acceptance_probability", ascending=False)
    n_total       = len(scores)

    best          = {"profit": -np.inf, "pct": 0.0, "conversions": 0, "roi": 0.0}
    breakeven_pct = None

    for pct in np.arange(0.01, 1.01, 0.01):
        n      = max(1, int(n_total * pct))
        convs  = int(sorted_scores.head(n)["target"].sum())
        rev    = convs * revenue_per_conversion
        cost   = n * contact_cost
        profit = rev - cost
        roi    = (profit / cost * 100) if cost > 0 else 0.0

        if breakeven_pct is None and profit >= 0:
            breakeven_pct = float(pct)

        if profit > best["profit"]:
            best = {"profit": profit, "pct": float(pct),
                    "conversions": convs, "roi": roi}

    return {
        "optimal_pct":            best["pct"],
        "max_profit":             best["profit"],
        "conversions_at_optimal": best["conversions"],
        "roi_at_optimal":         best["roi"],
        "breakeven_pct":          breakeven_pct,
    }


if __name__ == "__main__":
    result = simulate(target_pct=0.30)
    opt    = find_optimal()
    print(f"Optimal target : {opt['optimal_pct']:.0%}")
    print(f"Max profit     : ${opt['max_profit']:,.0f}")
    print(f"ROI at optimal : {opt['roi_at_optimal']:.1f}%")
