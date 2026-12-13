# Codebase Investigator benchmark

Hand-labelled ML projects used to measure the static rules (R1–R7).

```
python benchmark/run_benchmark.py          # table
python benchmark/run_benchmark.py --json   # machine-readable
```

| Split   | Projects | Written | Purpose |
|---------|----------|---------|---------|
| dev     | buggy_project (5 planted bugs), fixed_project (same code, repaired), clean_project (independent, correct) | alongside the rules | regression check |
| holdout | holdout_notebook, holdout_functions, holdout_timeseries, holdout_clean | **after** the rules were frozen | honest estimate |

A finding counts as a true positive when its rule, file and line (±2) match a
labelled bug. Anything else, including every finding on a clean project, is a
false positive. Labels describe what is actually wrong, not what a rule can see.

## Results (first and only holdout run, rules unchanged afterwards)

| Split   | TP | FP | FN | Precision | Recall |
|---------|----|----|----|-----------|--------|
| dev     | 5  | 0  | 0  | 1.00      | 1.00   |
| holdout | 5  | 2  | 3  | 0.71      | 0.63   |

The dev score is expected to be perfect because those files were written with
the rules. **Quote the holdout numbers**, and only as "on 8 labelled bugs in
4 small projects": the sample is far too small for a general accuracy claim.

### What the holdout exposed (known limits, not fixed to keep the numbers honest)

- **Missed, `holdout_functions`:** leakage, the unsaved preprocessing, and serving skew all
  happen through helper functions in another module (`build_matrix`,
  `make_transformers`). The rules follow data within one file only (see `RULE_LIMITS`).
- **False positive R4, `holdout_clean/service/inference.py`:** serving loads a whole
  Pipeline, so no separate `transform` call is needed. The rule cannot tell that
  the loaded object is a Pipeline.
- **False positive R7, `holdout_clean/model_training.py`:** a scaler fitted only for an
  evaluation run is "not saved", but the saved object is a full pipeline that
  contains its own scaler.

Any future rule change must be re-scored on a *new* holdout project, not on
these, because these have now been seen.
