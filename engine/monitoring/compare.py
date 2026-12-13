"""
Compare two prediction columns (e.g. current model vs challenger) on the same rows.

The difference in a metric gets a bootstrap confidence interval. If the interval
contains zero the verdict is "no clear difference": we do not pick a winner
from noise. Segments smaller than MIN_SEGMENT rows are reported, not judged.
"""

import numpy as np
import pandas as pd

MIN_SEGMENT = 30
N_BOOT = 500
MAX_SEGMENTS_PER_COLUMN = 20


def _metric(task):
    if task == 'regression':
        return 'MAE (lower is better)', lambda y, p: float(np.mean(np.abs(y - p))), False
    return 'accuracy', lambda y, p: float(np.mean(y == p)), True


def _labels(series, task):
    if task == 'regression':
        return pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
    values = series.to_numpy()
    numeric = pd.to_numeric(series, errors='coerce')
    if numeric.notna().all() and numeric.between(0, 1).all() and not set(numeric.unique()) <= {0, 1}:
        return (numeric >= 0.5).astype(int).to_numpy()      # probabilities -> labels
    return values


def _compare(y, a, b, task, rng):
    name, fn, higher = _metric(task)
    score_a, score_b = fn(y, a), fn(y, b)
    n = len(y)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        diffs[i] = fn(y[idx], b[idx]) - fn(y[idx], a[idx])
    low, high = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    if low <= 0 <= high:
        verdict = 'no clear difference'
    else:
        b_better = (low > 0) == higher
        verdict = 'B better' if b_better else 'A better'
    return {'metric': name, 'a': round(score_a, 4), 'b': round(score_b, 4),
            'difference_b_minus_a': round(score_b - score_a, 4),
            'ci95': [round(low, 4), round(high, 4)], 'verdict': verdict, 'n': int(n)}


def compare_predictions(df, target, pred_a, pred_b, segment_cols=(), task='classification', seed=0):
    for column in [target, pred_a, pred_b, *segment_cols]:
        if column not in df.columns:
            raise ValueError(f'Column "{column}" is not in the data.')
    if pred_a == pred_b:
        raise ValueError('Choose two different prediction columns.')
    data = df[[target, pred_a, pred_b, *segment_cols]].dropna(subset=[target, pred_a, pred_b])
    if len(data) < MIN_SEGMENT:
        raise ValueError(f'Need at least {MIN_SEGMENT} rows with a target and both predictions.')
    rng = np.random.default_rng(seed)
    y, a, b = (_labels(data[c], task) for c in (target, pred_a, pred_b))
    result = {'overall': _compare(y, a, b, task, rng), 'segments': [], 'pred_a': pred_a, 'pred_b': pred_b,
              'dropped_rows': int(len(df) - len(data))}
    for column in segment_cols:
        values = data[column].astype(str)
        for value in values.value_counts().index[:MAX_SEGMENTS_PER_COLUMN]:
            mask = (values == value).to_numpy()
            entry = {'column': column, 'value': value, 'n': int(mask.sum())}
            if mask.sum() < MIN_SEGMENT:
                entry.update(verdict='too few rows to judge')
            else:
                entry.update(_compare(y[mask], a[mask], b[mask], task, rng))
            result['segments'].append(entry)
    return result
