"""
run_pipeline.py
===============
Master pipeline script for ASIE. Run this once before launching the dashboard.

Steps:
  1. Data Generation    — simulate 5,000 customers + transactions
  2. Feature Engineering — build customer-level feature matrix
  3. Model Training      — train XGBoost, score all customers
  4. Revenue Simulation  — show AI vs random uplift at 30% targeting

Usage:
    python run_pipeline.py
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_generation     import generate, load as load_raw
from feature_engineering import build,    load as load_features
from train_model         import run as run_training
from revenue_simulation  import simulate

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    print("\n" + "=" * 55)
    print("  ASIE — Adaptive Sales Intelligence Engine")
    print("  Full Pipeline Run")
    print("=" * 55 + "\n")

    # Step 1
    print("▶  Step 1/4  Data Generation")
    if (DATA_DIR / "customers.csv").exists():
        print("   [skip] Data already exists. Delete data/ to regenerate.")
        customers, transactions = load_raw(DATA_DIR)
    else:
        customers, transactions = generate(save_files=True)

    # Step 2
    print("\n▶  Step 2/4  Feature Engineering")
    if (DATA_DIR / "features.csv").exists():
        print("   [skip] Features already exist.")
    else:
        build(customers, transactions, save_file=True)

    # Step 3
    print("\n▶  Step 3/4  Model Training")
    if (DATA_DIR / "customer_scores.csv").exists():
        print("   [skip] Scores already exist.")
    else:
        run_training()

    # Step 4
    print("\n▶  Step 4/4  Revenue Simulation (30% targeting)")
    result = simulate(target_pct=0.30, data_dir=DATA_DIR)

    print("=" * 55)
    print(f"  Pipeline complete.")
    print(f"  AI revenue uplift at 30%: {result.uplift_pct:+.1f}%")
    print(f"\n  Launch dashboard:")
    print(f"  streamlit run dashboard/app.py")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
