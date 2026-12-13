"""
One batch-monitoring check: reference data vs current data.

Signals: PSI per numeric/categorical feature, change in missing rate, and the
drop in a metric when both frames carry the target and a prediction column.
Returns plain dicts; persisting MonitoringRun/Alert rows is done by
webapp/services/batch_service.py.
"""

import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS = {'psi': 0.2, 'psi_critical': 0.5, 'missing_increase': 0.1, 'metric_drop': 0.05}
MIN_ROWS = 20
PSI_BINS = 10
EPS = 1e-4


def psi(reference, current):
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()
    if len(ref) < MIN_ROWS or len(cur) < MIN_ROWS:
        return None
    if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, PSI_BINS + 1)))
        if len(edges) < 3:
            ref, cur = ref.astype(str), cur.astype(str)
        else:
            edges[0], edges[-1] = -np.inf, np.inf
            r = np.histogram(ref, edges)[0] / len(ref)
            c = np.histogram(cur, edges)[0] / len(cur)
            return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))
    cats = set(ref.astype(str)) | set(cur.astype(str))
    r = ref.astype(str).value_counts(normalize=True)
    c = cur.astype(str).value_counts(normalize=True)
    return float(sum((c.get(k, 0) - r.get(k, 0)) * np.log((c.get(k, 0) + EPS) / (r.get(k, 0) + EPS)) for k in cats))


def _accuracy(frame, target, pred):
    rows = frame[[target, pred]].dropna()
    if len(rows) < MIN_ROWS:
        return None
    p = rows[pred]
    numeric = pd.to_numeric(p, errors='coerce')
    if numeric.notna().all() and numeric.between(0, 1).all() and not set(numeric.unique()) <= {0, 1}:
        p = (numeric >= 0.5).astype(int)
    return float((rows[target].astype(str).to_numpy() == p.astype(str).to_numpy()).mean())


def run_batch(reference, current, target=None, pred=None, thresholds=None, exclude=()):
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if len(reference) < MIN_ROWS or len(current) < MIN_ROWS:
        raise ValueError(f'Both datasets need at least {MIN_ROWS} rows.')
    shared = [c for c in reference.columns if c in current.columns and c not in (target, pred, *exclude)]
    if not shared:
        raise ValueError('The two datasets have no columns in common.')
    features, alerts = [], []
    for column in shared:
        value = psi(reference[column], current[column])
        miss_ref = float(reference[column].isna().mean())
        miss_cur = float(current[column].isna().mean())
        features.append({'feature': column, 'psi': None if value is None else round(value, 4),
                         'missing_reference': round(miss_ref, 4), 'missing_current': round(miss_cur, 4)})
        if value is not None and value >= t['psi']:
            severity = 'CRITICAL' if value >= t['psi_critical'] else 'HIGH'
            alerts.append({'alert_type': 'DRIFT', 'severity': severity, 'metric': f'psi:{column}',
                           'observed_value': round(value, 4), 'threshold': t['psi'],
                           'message': f'{column} distribution shifted (PSI {value:.2f}).'})
        if miss_cur - miss_ref >= t['missing_increase']:
            alerts.append({'alert_type': 'DATA_QUALITY', 'severity': 'MEDIUM', 'metric': f'missing_rate:{column}',
                           'observed_value': round(miss_cur, 4), 'threshold': round(miss_ref + t['missing_increase'], 4),
                           'message': f'{column} missing rate rose from {miss_ref:.1%} to {miss_cur:.1%}.'})
    performance = None
    if target and pred and all(c in f.columns for f in (reference, current) for c in (target, pred)):
        before, after = _accuracy(reference, target, pred), _accuracy(current, target, pred)
        if before is not None and after is not None:
            performance = {'metric': 'accuracy', 'reference': round(before, 4), 'current': round(after, 4),
                           'drop': round(before - after, 4)}
            if before - after >= t['metric_drop']:
                alerts.append({'alert_type': 'PERFORMANCE', 'severity': 'HIGH', 'metric': 'accuracy',
                               'observed_value': round(after, 4), 'threshold': round(before - t['metric_drop'], 4),
                               'message': f'Accuracy fell from {before:.1%} to {after:.1%}.'})
    worst = max((a['severity'] for a in alerts), key=['MEDIUM', 'HIGH', 'CRITICAL'].index, default=None)
    health = {'CRITICAL': 'CRITICAL', 'HIGH': 'WARNING', 'MEDIUM': 'WARNING', None: 'HEALTHY'}[worst]
    return {'features': sorted(features, key=lambda f: -(f['psi'] or 0)), 'performance': performance,
            'alerts': alerts, 'health_status': health, 'thresholds': t,
            'rows': {'reference': int(len(reference)), 'current': int(len(current))}}
