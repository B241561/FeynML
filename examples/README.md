# FeynML demo kit

`python examples/generate_demo.py` writes a synthetic loan dataset with known, planted problems into `examples/demo/`. The seed is fixed, so every run produces identical files.

| File | What it is |
|---|---|
| `loan_demo.csv` | 350 applications. Use this for the main analysis. |
| `loan_reference.csv` | First 175 rows (the "training" period). |
| `loan_current.csv` | Last 175 rows (the "production" period, drifted). |
| `loan_model.joblib` | Logistic regression trained on the reference rows. Desktop Edition only. |
| `planted_label_flips.csv` | The row numbers whose label was deliberately flipped. |

## Columns
`applicant_id`, `age`, `income`, `credit_score`, `debt_to_income`, `loan_amount`, `employment_years`, `group` (sensitive attribute, A/B), `application_date`, `defaulted` (target), `collections_flag`, `prediction` (model score).

## Planted problems and what should catch them

Measured on the generated data with target `defaulted`, prediction `prediction`, sensitive `group`, timestamp `application_date`.

| Planted problem | How it is planted | Module | Result |
|---|---|---|---|
| Drift | Rows 175+: income ×1.35, credit score −60 | Drift | Caught: `income`, `credit_score` (CRITICAL) |
| Target leakage | `collections_flag` is recorded after the outcome and matches it 97% of the time | Leakage | Caught: `collections_flag`, score 0.94 |
| Fairness gap | Model score +0.30 for group B | Fairness | Caught: demographic parity gap 0.21 (MEDIUM) |
| Label noise | 8% of labels (28 rows) flipped | Label noise | Partly: flagged, but 170 rows instead of 28. Of the 100 rows listed, 19 are planted flips (68% of all flips) |
| Calibration (side effect) | The +0.30 bias breaks calibration | Calibration | Caught: ECE 0.13 (HIGH) |
| No missing data | None planted | Missing data | Correctly reports nothing |

The label-noise detector overestimates noise on this data, partly because it works from the (biased) prediction column. Treat its count as a lower-confidence signal.
