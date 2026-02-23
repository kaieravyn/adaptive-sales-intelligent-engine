"""
train_model.py
==============
Trains an XGBoost binary classifier to predict whether a customer
will accept a promotional offer.

Pipeline:
  1. Load features.csv (built by feature_engineering.py)
  2. Stratified 80/20 train/test split
  3. Train XGBoost with fixed hyperparameters
  4. Evaluate: ROC-AUC, Accuracy, Classification Report
  5. Save model as models/xgb_model.pkl
  6. Save feature importance plot as models/feature_importance.png
  7. Score all customers → data/customer_scores.csv

Author: ASIE Project
"""

import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR  = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# ── Feature list (must match feature_engineering.py output) ───────────────────
FEATURES = [
    # RFM
    "recency",
    "frequency",
    "monetary",
    # Spending profile
    "avg_ticket_size",
    "spending_volatility",
    "total_transactions",
    # Behaviour-category affinity (transaction-derived)
    "affinity_low_ticket_recurring",
    "affinity_low_ticket_impulse",
    "affinity_mid_ticket_considered",
    "affinity_high_ticket_commitment",
    "affinity_subscription_model",
    # Promo behaviour
    "promos_shown",
    "promo_response_rate",
    # Customer segment (one-hot encoded)
    "seg_value_seeker",
    "seg_impulse_buyer",
    "seg_researcher",
    "seg_premium",
    "seg_subscriber",
    # Demographics
    "income_level",
]

TARGET = "target"

# Human-readable labels for feature importance chart
FEATURE_LABELS = {
    "affinity_low_ticket_recurring":   "Affinity: Low-Ticket Recurring",
    "affinity_low_ticket_impulse":     "Affinity: Low-Ticket Impulse",
    "affinity_mid_ticket_considered":  "Affinity: Mid-Ticket Considered",
    "affinity_high_ticket_commitment": "Affinity: High-Ticket Commitment",
    "affinity_subscription_model":     "Affinity: Subscription Model",
    "seg_value_seeker":                "Segment: Value Seeker",
    "seg_impulse_buyer":               "Segment: Impulse Buyer",
    "seg_researcher":                  "Segment: Researcher",
    "seg_premium":                     "Segment: Premium",
    "seg_subscriber":                  "Segment: Subscriber",
    "promo_response_rate":             "Promo Response Rate",
    "promos_shown":                    "Promos Shown",
    "spending_volatility":             "Spending Volatility",
    "avg_ticket_size":                 "Avg Ticket Size",
    "total_transactions":              "Total Transactions",
    "income_level":                    "Income Level",
    "recency":                         "Recency",
    "frequency":                       "Frequency",
    "monetary":                        "Monetary Value",
}


# ── I/O helpers ────────────────────────────────────────────────────────────────

def load_features(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load features.csv. Raises FileNotFoundError if not found."""
    p = data_dir / "features.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"features.csv not found at {p}. "
            "Run feature_engineering.py first."
        )
    return pd.read_csv(p)


def save_model(model: XGBClassifier, model_dir: Path = MODEL_DIR) -> Path:
    """Pickle the trained model to models/xgb_model.pkl."""
    model_dir.mkdir(parents=True, exist_ok=True)
    p = model_dir / "xgb_model.pkl"
    with open(p, "wb") as f:
        pickle.dump(model, f)
    print(f"[model] Saved → {p}")
    return p


def load_model(model_dir: Path = MODEL_DIR) -> XGBClassifier:
    """Load pickled model. Raises FileNotFoundError if missing."""
    p = model_dir / "xgb_model.pkl"
    if not p.exists():
        raise FileNotFoundError(
            f"No model found at {p}. Run train_model.py first."
        )
    with open(p, "rb") as f:
        return pickle.load(f)


# ── Training pipeline ──────────────────────────────────────────────────────────

def split(df: pd.DataFrame):
    """Stratified 80/20 train/test split."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train(X_tr, y_tr, X_te, y_te) -> XGBClassifier:
    """
    Fit XGBoost and print evaluation metrics.

    Hyperparameters chosen for a balance of accuracy and interpretability:
      n_estimators=200, max_depth=4, learning_rate=0.05,
      subsample=0.8, colsample_bytree=0.8
    """
    model = XGBClassifier(
        n_estimators     = 200,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        eval_metric      = "logloss",
        random_state     = 42,
        n_jobs           = -1,
    )

    print("[model] Training XGBoost classifier...")
    model.fit(X_tr, y_tr)

    y_prob = model.predict_proba(X_te)[:, 1]
    y_pred = model.predict(X_te)
    auc    = roc_auc_score(y_te, y_prob)
    acc    = accuracy_score(y_te, y_pred)

    print(f"\n{'='*45}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"{'='*45}")
    print(classification_report(y_te, y_pred,
                                target_names=["No Accept", "Accept"]))
    return model


def save_importance_plot(model: XGBClassifier,
                         model_dir: Path = MODEL_DIR) -> None:
    """Save a horizontal bar chart of feature importances."""
    imp = pd.Series(model.feature_importances_, index=FEATURES)
    imp.index = [FEATURE_LABELS.get(f, f) for f in imp.index]
    imp = imp.sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    imp.plot(kind="barh", ax=ax, color="#4D9FFF")
    ax.set_facecolor("#0F1623")
    fig.patch.set_facecolor("#0A0E17")
    ax.tick_params(colors="#5A7089", labelsize=9)
    ax.set_title("Feature Importance — XGBoost", fontsize=13, color="#E2EAF6", pad=10)
    ax.set_xlabel("Importance Score", color="#5A7089")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1C2333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = model_dir / "feature_importance.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[model] Feature importance plot → {path}")


def score_all(model: XGBClassifier, df: pd.DataFrame) -> pd.DataFrame:
    """
    Score every customer with their predicted acceptance probability.
    Saves to data/customer_scores.csv.
    """
    proba  = model.predict_proba(df[FEATURES])[:, 1]
    scores = pd.DataFrame({
        "customer_id":            df["customer_id"],
        "acceptance_probability": proba,
        "target":                 df[TARGET],
    })
    out = DATA_DIR / "customer_scores.csv"
    scores.to_csv(out, index=False)
    print(f"[model] Customer scores saved → {out}")
    return scores


# ── Pipeline entry point ───────────────────────────────────────────────────────

def run() -> tuple:
    """
    Full model pipeline: load → split → train → save → score.

    Returns:
        model  (XGBClassifier)
        scores (pd.DataFrame) — one row per customer with acceptance_probability
    """
    df = load_features()
    X_tr, X_te, y_tr, y_te = split(df)
    model  = train(X_tr, y_tr, X_te, y_te)
    save_model(model)
    save_importance_plot(model)
    scores = score_all(model, df)
    return model, scores


if __name__ == "__main__":
    run()
