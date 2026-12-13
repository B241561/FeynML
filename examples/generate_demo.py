"""
Reproducible FeynML demo kit: a synthetic loan dataset with planted problems.

Run from the project root:  python examples/generate_demo.py
Writes into examples/demo/ (always the same output for the same SEED).

Planted problems (see examples/README.md):
  1. Drift        - second half of the rows: income up, credit_score down
  2. Leakage      - collections_flag is recorded AFTER the outcome (~ target)
  3. Label noise  - LABEL_NOISE_RATE of the default labels are flipped
  4. Fairness gap - the model's scores are inflated for group "B"
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SEED = 42
N_ROWS = 350
LABEL_NOISE_RATE = 0.08
FAIRNESS_BIAS = 0.30
FEATURES = ["age", "income", "credit_score", "debt_to_income", "loan_amount", "employment_years"]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo")


def _applicants(rng, n, drifted):
    income = rng.normal(52000, 12000, n)
    credit = rng.normal(680, 55, n)
    if drifted:
        income = income * 1.35
        credit = credit - 60
    return pd.DataFrame({
        "age": rng.integers(21, 70, n),
        "income": income.round(0),
        "credit_score": credit.clip(300, 850).round(0),
        "debt_to_income": rng.uniform(0.05, 0.6, n).round(3),
        "loan_amount": rng.normal(15000, 5000, n).clip(1000).round(0),
        "employment_years": rng.integers(0, 30, n),
        "group": rng.choice(["A", "B"], n),
    })


def _true_default(rng, df):
    logit = 3.0 * (-0.012 * (df.credit_score - 680) + 4.0 * (df.debt_to_income - 0.3)
                   - 0.00002 * (df.income - 52000))
    return (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    half = N_ROWS // 2
    df = pd.concat([_applicants(rng, half, False), _applicants(rng, N_ROWS - half, True)],
                   ignore_index=True)
    df.insert(0, "applicant_id", [f"APP{100000 + i}" for i in range(N_ROWS)])
    df["application_date"] = pd.date_range("2025-01-01", periods=N_ROWS, freq="D").strftime("%Y-%m-%d")
    clean = _true_default(rng, df)

    noisy = clean.copy()
    flipped = rng.choice(N_ROWS, int(N_ROWS * LABEL_NOISE_RATE), replace=False)
    noisy[flipped] = 1 - noisy[flipped]
    df["defaulted"] = noisy

    # Post-outcome field: agrees with the label 97% of the time.
    agree = rng.random(N_ROWS) < 0.97
    df["collections_flag"] = np.where(agree, noisy, 1 - noisy)

    model = LogisticRegression(max_iter=1000).fit(df.loc[:half - 1, FEATURES], noisy[:half])
    score = model.predict_proba(df[FEATURES])[:, 1]
    score = np.where(df.group == "B", score + FAIRNESS_BIAS, score)
    df["prediction"] = score.clip(0.01, 0.99).round(4)

    planted = {"flipped_rows": sorted(int(i) for i in flipped), "drift_starts_at_row": half}
    return df, model, planted


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df, model, planted = build()
    half = planted["drift_starts_at_row"]
    df.to_csv(os.path.join(OUT_DIR, "loan_demo.csv"), index=False)
    df.iloc[:half].to_csv(os.path.join(OUT_DIR, "loan_reference.csv"), index=False)
    df.iloc[half:].to_csv(os.path.join(OUT_DIR, "loan_current.csv"), index=False)
    joblib.dump(model, os.path.join(OUT_DIR, "loan_model.joblib"))
    pd.Series(planted["flipped_rows"], name="row").to_csv(
        os.path.join(OUT_DIR, "planted_label_flips.csv"), index=False)
    print(f"Wrote {len(df)} rows and the model to {OUT_DIR}")


if __name__ == "__main__":
    main()
