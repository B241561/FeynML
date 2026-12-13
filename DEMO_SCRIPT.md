# FeynML: 2-minute demo

Before you start: run `python examples/generate_demo.py` and log in to FeynML.

| Time | Click | Say |
|---|---|---|
| 0:00 | Open the upload page | "This is a loan-approval model. Its accuracy dropped in production, and I want to know why." |
| 0:10 | Upload `examples/demo/loan_demo.csv` | "One file: 350 applications, the model's score, and the real outcome." |
| 0:20 | Set target `defaulted`, prediction `prediction`, sensitive `group`, time `application_date`; click Run | "FeynML runs about fifteen checks in parallel: drift, leakage, fairness, calibration, label noise and more." |
| 0:40 | Dashboard: risk score and top causes | "It ranks the causes. Top one: `collections_flag` leaks the answer." |
| 0:55 | Leakage section | "That column is filled in after a customer defaults, so the model sees the future. It must be dropped." |
| 1:10 | Drift section | "Income and credit score shifted in the second half of the year. The model was trained on a different population." |
| 1:25 | Fairness section | "Group B gets approved far more often for the same risk. That is a compliance problem." |
| 1:40 | Audience selector → Executive | "The same findings, rewritten for an executive or a loan officer." |
| 1:50 | Export PDF | "And a report I can hand to the team." |

If something looks off live, say so: the label-noise count is known to be overestimated on this data.
