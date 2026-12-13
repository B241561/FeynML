"""
Failure Memory: a per-user notebook of past failures and how they were fixed.

Stored as one JSON file per user (no database table):
    <data dir>/memory/user_<id>.json

Only entries the user confirmed are used for matching, and every match says
exactly which signals it shares with the current case.
"""

import json
import os
import tempfile
import threading
import time
import uuid

MATCH_THRESHOLD = 0.3
MAX_ENTRIES = 500
MAX_SIGNALS = 100
_lock = threading.Lock()


def _file(base_dir, user_id):
    return os.path.join(base_dir, 'memory', f'user_{int(user_id)}.json')


def _load(base_dir, user_id):
    try:
        with open(_file(base_dir, user_id), encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save(base_dir, user_id, entries):
    path = _file(base_dir, user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.mem_')
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump(entries, handle, indent=1)
    os.replace(tmp, path)


def clean_signals(signals):
    """Signals are short strings such as 'drift:income' or 'rule:R1'."""
    if not isinstance(signals, (list, tuple, set)):
        return []
    return sorted({str(s)[:120] for s in signals if isinstance(s, str) and ':' in s})[:MAX_SIGNALS]


def signals_from_graph(graph):
    signals = set()
    for node in graph.nodes.values():
        if node.kind == 'issue':
            signal = node.id.replace('issue:', '', 1)
            if signal.startswith('slice:'):
                continue                    # slice numbers are not comparable across cases
            signals.add(signal if ':' in signal else signal + ':dataset')
        elif node.kind == 'code_finding':
            signals.add('rule:' + node.id.split(':')[1])
    return sorted(signals)


def list_entries(base_dir, user_id):
    return _load(base_dir, user_id)


def remember(base_dir, user_id, title, signals, resolution='', now=None):
    signals = clean_signals(signals)
    if not signals:
        raise ValueError('Nothing to remember: the case has no issue signals.')
    entry = {'id': uuid.uuid4().hex[:12], 'title': (title or 'Untitled failure')[:200],
             'signals': signals, 'resolution': (resolution or '')[:4000],
             'confirmed': False, 'created_at': now or time.time()}
    with _lock:
        entries = _load(base_dir, user_id)
        if len(entries) >= MAX_ENTRIES:
            raise ValueError(f'Failure Memory is full ({MAX_ENTRIES} entries). Delete some first.')
        entries.append(entry)
        _save(base_dir, user_id, entries)
    return entry


def _update(base_dir, user_id, entry_id, change):
    with _lock:
        entries = _load(base_dir, user_id)
        found = False
        for entry in entries:
            if entry['id'] == entry_id:
                change(entry)
                found = True
        if found:
            _save(base_dir, user_id, entries)
    return found


def confirm(base_dir, user_id, entry_id, resolution=None):
    def change(entry):
        entry['confirmed'] = True
        if resolution is not None:
            entry['resolution'] = resolution[:4000]
    return _update(base_dir, user_id, entry_id, change)


def delete(base_dir, user_id, entry_id):
    with _lock:
        entries = _load(base_dir, user_id)
        kept = [e for e in entries if e['id'] != entry_id]
        if len(kept) != len(entries):
            _save(base_dir, user_id, kept)
    return len(kept) != len(entries)


def _describe(signal):
    kind, _, name = signal.partition(':')
    return {'drift': f'"{name}" drifted', 'leakage': f'"{name}" was a leakage suspect',
            'missing': f'"{name}" had missing values', 'fairness': f'fairness gap on "{name}"',
            'rule': f'code rule {name} fired', 'calibration': 'poor calibration',
            'label_noise': 'label noise'}.get(kind, signal)


def match(base_dir, user_id, signals, threshold=MATCH_THRESHOLD):
    current = set(clean_signals(signals))
    if not current:
        return []
    matches = []
    for entry in _load(base_dir, user_id):
        if not entry.get('confirmed'):
            continue
        past = set(entry.get('signals', []))
        shared = current & past
        score = len(shared) / len(current | past) if past else 0
        if shared and score >= threshold:
            matches.append({'entry': entry, 'score': round(score, 2),
                            'reasons': [_describe(s) for s in sorted(shared)]})
    return sorted(matches, key=lambda m: -m['score'])
