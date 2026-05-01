# HungerStation Wastage Reduction — Strategy & Pipeline

> **Reduce post-pickup wastage by 50% in 9 months.**
> A complete, reproducible analytical pipeline + 5-lever strategic portfolio
> sized via residual-flow simulation against the case-study dataset.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: PEP 8](https://img.shields.io/badge/code%20style-PEP%208-orange.svg)](https://peps.python.org/pep-0008/)

---

## TL;DR

Post-pickup wastage costs HungerStation **SAR 933,669/month** (≈ SAR 11.2M annualised).
The five-lever portfolio in this repo prevents **50% (base case) to 58% (aggressive)**
of that loss within 9 months, sized via a residual-flow simulator that does not
double-count overlap between levers. The supporting risk model is **leakage-free
(ROC-AUC 0.786 CV5)** with **8.7× lift at top-1%** — used for L0 hard-gating and
L4 fraud detection.

```
Base case:        50.3% reduction · SAR 5.6M / yr
Aggressive case:  58.3% reduction · SAR 6.5M / yr
Conservative:     37.0% reduction · SAR 4.1M / yr
```

---

## What this repo does

A single end-to-end pipeline (`src/main.py`, ~2,900 lines) that:

1. **Ingests** the case-study workbook (`Wastage_Case_Study-_Salman_Aboud.xlsx`),
   handling Excel's date-locale flip corruption and lookup-table contamination
2. **Validates** the data: cohort split (A/B/C/D), `picked_up` semantics check,
   loss model under three scenarios
3. **Diagnoses** wastage drivers: reason Pareto, cohort comparisons, city
   concentration, payment-method risk amplification (3.4×), value-band over-index
4. **Trains** a leakage-free risk model (HistGradientBoostingClassifier with
   stratified 5-fold CV) and produces decile lift, calibration, and feature
   importance
5. **Sizes** the five-lever portfolio via residual-flow simulation under three
   scenarios (conservative / base / aggressive)
6. **Writes** all deliverables: executive summary, director Q&A, assumptions
   register, slide blueprint, roadmap, ROI sensitivity, lever savings, model
   metrics, and 13 charts

---

## Repository structure

```
.
├── src/
│   └── main.py                    # Single end-to-end pipeline
├── data/
│   └── README.md                  # Where to place the case-study workbook
├── docs/
│   ├── CHANGELOG_DETAILED.md      # Full v1 → v2.2.1 development log
│   ├── METHODOLOGY.md             # Residual-flow simulator math
│   └── ASSUMPTIONS.md             # 12-row assumption register
├── scripts/
│   └── run_pipeline.sh            # One-command runner
├── outputs/                       # (Generated — gitignored)
│   ├── executive_summary.md
│   ├── director_qna.md
│   ├── assumptions_register.md
│   ├── data_validation_report.md
│   ├── final_submission_checklist.md
│   ├── slide_blueprint.json
│   ├── roadmap.csv
│   ├── baseline_summary.json
│   ├── model_metrics.json
│   ├── charts/                    # 13 PNG charts
│   └── tables/                    # 19 CSV tables
├── .github/workflows/
│   └── ci.yml                     # GitHub Actions: lint + smoke test
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quick start

### Prerequisites

- Python 3.10 or 3.11 (3.12 not yet tested)
- ~2 GB RAM during model training
- The case-study workbook placed at `data/Wastage_Case_Study-_Salman_Aboud.xlsx`

### Install

```bash
git clone https://github.com/<your-org>/hungerstation-wastage-reduction.git
cd hungerstation-wastage-reduction

python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run

```bash
# Place the workbook
cp /path/to/Wastage_Case_Study-_Salman_Aboud.xlsx data/

# Run the full pipeline (~3 min, training included)
bash scripts/run_pipeline.sh

# Or directly
python src/main.py
```

Outputs land in `outputs/` (executive summary, charts, tables, JSON).

### Headline outputs after a run

```
outputs/executive_summary.md          # Why · What · Who · When narrative
outputs/director_qna.md               # 12 pre-prepared Q&A defenses
outputs/assumptions_register.md       # 12-row sensitivity register
outputs/data_validation_report.md     # 10-section ingest validation
outputs/charts/07_lever_savings.png   # Annual prevention by lever (base)
outputs/charts/12_feature_importance.png  # What the model actually sees
outputs/tables/path_to_50_scenarios.csv   # Conservative / base / aggressive
outputs/tables/lever_savings.csv          # Per-lever residual-flow sizing
```

---

## The five-lever portfolio

| # | Lever | Mechanism | Addressable | Prevented (base) |
|---|---|---|---:|---:|
| **L0** | **Reliability-Gated Checkout** | Hard-block by customer history × payment × risk score; address + phone validation | 36.0% | **30.6%** |
| **L1** | **Channel-Switched Reach Stack** | In-app push + chat as PRIMARY contact; phone is fallback | 17.1% | 8.6% |
| **L2** | **COD Friction by Design** | Refundable deposit (forfeited on wastage) + 5-min free-cancel window | 13.2% | 5.3% |
| **L3** | **Vendor Quality Loop** | Pickup receipt-match + auto-pause vendors at >2× peer wastage | 7.3% | 4.0% |
| **L4** | **Risk-Scored Dispatch + Fraud** | Model top-1% (8.7× lift) → fraud gating; top-10% → dispatch routing | 6.2% | 1.9% |
| | **TOTAL (residual-flow accounted)** | | | **50.3%** |

Levers operate in `sequence_order`: each catches a per-reason fraction of the
*residual* loss not yet prevented by upstream levers, then prevents
`success_rate × caught`. Mathematics in `docs/METHODOLOGY.md`.

---

## Methodology highlights

**Residual-flow simulator (`simulate_portfolio`)** — avoids the L0/L1
double-counting that a flat addressable-share sum would produce on shared
reasons (`customer_unreachable_via_phone` is in both L0's and L1's catch set).
Total prevention per reason is bounded by 100% by construction.

**Leakage-free model** — explicitly excludes `failure_reason_name`,
`failure_reason_id`, `root_cause`, `is_failed`, `avoidability`, and `adjust_id`
from features. CV-5 ROC-AUC drops from a leaky 0.977 → honest 0.786 once these
are removed; the 0.977 was the answer being given to the model, not skill.

**Date-locale flip detection** — the supplied workbook had ~145k rows stored
as `datetime` with day fixed to 7 (locale flip during save). The parser detects
this empirically and recovers the true dates.

**`picked_up` semantics flag** — within failed orders, `picked_up == 1` is
50.7% (a coin flip), suggesting the field may not behave as case-prompt
implies. Surfaced as a known data-quality limitation; strategy is robust
because levers are sized off the failure-reason Pareto, not `picked_up`.

**Three-scenario loss model** — conservative (85% of order value),
base (= order value, ratio = 1.00, matches data), aggressive (+ rider payout
+ conditional support + credit). v1's inflated 153% loss-to-order-value ratio
is corrected.

---

## Data schema

The pipeline expects the workbook at `data/Wastage_Case_Study-_Salman_Aboud.xlsx`
with sheet `"Simulated Raw Data for Wastage "` (note trailing space in original).

Required columns:

```
operation_day              datetime / string
order_state_id             string ('failed' or 'success')
picked_up                  binary (0/1)
customer_id                string
amount                     numeric (SAR)
failure_reason_id          int (NULL for successful)
failure_reason_name        string (NULL for successful)
payment_method_name        string ('cash' / 'card' / 'wallet' / etc.)
city_id                    int
delivery_provider          string
adjust_id                  int (excluded from model — leakage)
order_state_name           string (used for validation, not features)
```

Lookup-table contamination in unused columns is dropped on ingest and logged.

---

## CI / GitHub Actions

The included workflow (`.github/workflows/ci.yml`) runs on every PR:

- `flake8` (PEP 8)
- `pip check` for dependency conflicts
- A smoke test that confirms `python src/main.py --help` doesn't crash

A full pipeline run requires the case-study workbook (not committed —
`data/*.xlsx` is gitignored).

---

## Reproducibility

- Random seeds set: `numpy=42`, `sklearn` stratified-k-fold uses
  `random_state=42`
- All outputs deterministic given the same input workbook
- Runtime: ~3 min on a modern laptop (Python 3.11, 16 GB RAM)
- Memory peak: ~2 GB during model training

---

## Author & context

Salman Aboud — submission for HungerStation Logistics Optimization Assistant
Manager Candidate (2026).

This repo is the analytical backing for an 18-slide executive deck
(separate file). The deck consumes `outputs/executive_summary.md`,
`outputs/charts/*.png`, and `outputs/tables/*.csv`.

---

## License

MIT. See `LICENSE`. The case-study dataset (`data/*.xlsx`) is **not** under
this license — it remains the property of HungerStation / Delivery Hero and
is gitignored.

---

## Contributing

This is a single-author submission, but PRs are welcome for:

- Schema robustness (different column orderings, extra columns)
- Additional levers
- Multi-month seasonality handling
- Integration tests
- Documentation
