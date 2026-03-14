# Adaptive Sales Intelligence Engine (ASIE)

> **Industry-agnostic ML targeting system that predicts which customers will accept a promotion — before the campaign runs.**

---

## The Problem: Why Mass Targeting Fails

Working as a bank teller, I was required to offer financial products — credit cards, loans, insurance — to nearly every customer who walked in.

The process looked like this:

- A customer comes to deposit cash
- I offer them a credit card they never asked about
- They decline, feel mildly annoyed, and leave
- I move to the next customer and repeat

The conversion rate was low. The customer experience was worse. And the targeting logic was simple: *offer everything to everyone and hope something sticks.*

This is not a bank-specific problem. Any business running promotional campaigns faces the same trade-off: **the cost of reaching everyone vs. the benefit of converting the right people.**

Mass targeting has three compounding failures:

1. **Wasted spend** — contacting customers who will never convert drains budget with zero return
2. **No prioritisation** — without scoring, every customer looks identical; high-intent buyers are invisible
3. **Damaged experience** — irrelevant offers erode trust and customer satisfaction over time

---

## The Solution: ASIE

ASIE (Adaptive Sales Intelligence Engine) is a machine learning targeting system that replaces mass outreach with ranked, probability-driven decisions.

Instead of offering everything to everyone, ASIE:

1. Learns which customers are most likely to accept a promotion
2. Ranks all customers by predicted acceptance probability
3. Concentrates campaign spend on the highest-intent segment
4. Measures the revenue difference versus random targeting

The result is more conversions, higher profit, and a better customer experience — from the same campaign budget.

---

## Architecture

```
adaptive-sales-ai/
│
├── src/
│   ├── data_generation.py      # Simulate 5,000 customers + 6 months transactions
│   ├── feature_engineering.py  # Build customer-level RFM + behaviour features
│   ├── train_model.py          # Train XGBoost, evaluate, score all customers
│   └── revenue_simulation.py   # A/B revenue comparison: random vs AI targeting
│
├── dashboard/
│   └── app.py                  # Streamlit interactive dashboard
│
├── models/                     # Saved model artefacts (.pkl, plots)
├── data/                       # Generated CSVs (gitignored)
├── run_pipeline.py             # One-command pipeline runner
├── requirements.txt
└── README.md
```

**Pipeline flow:**

```
data_generation.py
       ↓
feature_engineering.py
       ↓
train_model.py  →  models/xgb_model.pkl
       ↓
revenue_simulation.py  →  AI vs Random uplift
       ↓
dashboard/app.py  →  Streamlit UI
```

---

## Behaviour-Based Product Categories

Product types are defined by **purchase behaviour**, not product names. This makes ASIE deployable across any industry without changing the core logic.

| Category | Behaviour | Examples |
|---|---|---|
| `low_ticket_recurring` | Frequent, low-cost repeat purchases | Coffee, small retail |
| `low_ticket_impulse` | Unplanned add-ons or accessories | Extras, upgrades |
| `mid_ticket_considered` | Evaluated, moderate-cost decisions | Electronics, mid-range services |
| `high_ticket_commitment` | Long-decision, high-cost commitments | Loans, premium memberships |
| `subscription_model` | Recurring subscription services | SaaS, streaming, insurance |

A high-ticket commitment customer behaves the same whether buying a mortgage, enterprise software, or premium insurance. The model learns the behaviour pattern — not the product name.

---

## Customer Segments

Five behavioural archetypes drive affinity scores and acceptance logic:

| Segment | Tendency |
|---|---|
| `value_seeker` | High affinity for low-ticket recurring products |
| `impulse_buyer` | Responds well to impulse categories; poor mid-ticket |
| `researcher` | Converts on evaluated, mid-ticket products |
| `premium` | High income; responds to high-commitment offers |
| `subscriber` | Strong recurring service preference |

---

## Feature Engineering

One row per customer. Features used in the model:

| Group | Features |
|---|---|
| RFM | `recency`, `frequency`, `monetary` |
| Spending | `avg_ticket_size`, `spending_volatility`, `total_transactions` |
| Affinity | `affinity_low_ticket_recurring`, `affinity_low_ticket_impulse`, `affinity_mid_ticket_considered`, `affinity_high_ticket_commitment`, `affinity_subscription_model` |
| Promo | `promos_shown`, `promo_response_rate` |
| Segment | `seg_value_seeker`, `seg_impulse_buyer`, `seg_researcher`, `seg_premium`, `seg_subscriber` |
| Demographics | `income_level` |

**Target variable:** Binary — did this customer accept at least one promotion?

---

## Model

**Algorithm:** XGBoost Binary Classifier

**Why XGBoost:**
- State-of-the-art performance on tabular data
- Handles missing values natively
- Built-in regularisation prevents overfitting
- Outputs calibrated probabilities (not just 0/1 predictions)
- Feature importance is interpretable by stakeholders

**Hyperparameters:**

```python
XGBClassifier(
    n_estimators     = 200,
    max_depth        = 4,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = "logloss",
    random_state     = 42,
)
```

**Evaluation:**
- Primary metric: **ROC-AUC** (measures ranking quality — the right metric for targeting)
- Split: 80/20 stratified train/test

---

## Revenue Simulation

The simulation compares two strategies at the same targeting budget:

| | Scenario A: Random | Scenario B: AI |
|---|---|---|
| **Selection** | Random 30% of customers | Top 30% by predicted probability |
| **Intelligence** | None | XGBoost acceptance probability |
| **Expected Result** | Baseline | Higher conversion rate |

**Business assumptions (configurable in dashboard):**
- Revenue per accepted promotion: **$50**
- Cost to contact each customer: **$5**

**Key metrics computed:**
- Total revenue (A vs B)
- Total profit after contact costs
- Revenue uplift (%)
- Conversion rate difference
- ROI comparison
- Optimal targeting % (profit-maximising threshold)

---

## Results

At 30% targeting threshold across 5,000 customers:

| Metric | Random Targeting | AI Targeting | Uplift |
|---|---|---|---|
| Conversion Rate | ~baseline | Higher | Measurable gain |
| Revenue | Baseline | Improved | **+30%+ typical** |
| Profit | Baseline | Higher | Cost-adjusted |
| ROI | Baseline | Higher | Per-dollar improvement |

*Results vary by random seed and simulation run. The core signal — AI targeting outperforms random — is consistent across all runs due to the structured behavioural logic in data generation.*

---

## Dashboard

Interactive Streamlit dashboard with:

- **Targeting % slider** — adjust from 5% to 60%, all metrics update live
- **Revenue comparison chart** — Random vs AI bar chart
- **Score distribution** — histogram with targeting threshold line
- **Profit curve** — sweep all thresholds to find the optimal targeting %
- **Behaviour breakdown** — conversion rate by category and by customer segment
- **Strategy comparison table** — full metric-by-metric breakdown
- **Customer priority list** — top customers ranked by score with progress bars
- **Business intelligence summary** — plain-English interpretation of every metric

**Launch:**

```bash
# One-time pipeline run (generates all data)
python run_pipeline.py

# Launch dashboard
streamlit run dashboard/app.py
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/yourusername/adaptive-sales-ai.git
cd adaptive-sales-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full pipeline (data → features → model → scores)
python run_pipeline.py

# 4. Launch dashboard
streamlit run dashboard/app.py
```

**Requirements:** Python 3.10+

---

## Ethical Considerations

This project is built on synthetic data and designed for demonstration purposes. In a real deployment, several ethical considerations apply:

**Income-based targeting** — Using income as a targeting signal for financial products must be reviewed against fair lending regulations. Excluding protected characteristics is not sufficient; proxy features can reproduce discriminatory outcomes.

**Privacy and opt-out** — Customers must have the right to opt out of AI-driven targeting decisions. GDPR, CCPA, and equivalent frameworks impose specific obligations on automated profiling.

**Transparency** — Customers should know when automated systems are influencing the offers they receive. Explainability (SHAP values, feature importance) helps communicate model decisions to affected individuals and regulators.

**Feedback loops** — Consistently under-targeting a customer segment reduces their score over time, permanently suppressing their access to beneficial offers. Regular audits and counterfactual testing are necessary.

**Model drift** — This system uses a static trained model. In production, customer behaviour changes over time. Retraining pipelines and performance monitoring are required for sustained accuracy.

---

## Future Improvements

- **Online learning** — Update model probabilities as new transaction data arrives
- **Multi-armed bandit** — Move from targeting threshold to dynamic exploration/exploitation
- **SHAP explanations** — Per-customer feature attribution for compliance and transparency
- **Retraining pipeline** — Scheduled model refresh with drift detection
- **A/B test framework** — Statistical significance testing for uplift measurement
- **Segmentation analysis** — Cluster customers before scoring for more targeted campaigns
- **Cost-sensitive learning** — Weight misclassification costs by product margin

---

## Author

Built as a portfolio project to demonstrate applied ML thinking, business-aware engineering, and revenue-driven modelling.

Inspired by real observations as a bank teller — where the gap between mass outreach and intelligent targeting was obvious, costly, and solvable.

---

*ASIE uses synthetic data throughout. No real customer data was used or referenced.*
