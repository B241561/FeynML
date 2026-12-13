"""
Deterministic ML bug rules over a project map (engine/codebase/mapper.py).

No LLM, no execution. Each finding:
  rule_id, file, line, severity, evidence, explanation, suggested_fix, confidence

Known blind spots are listed in RULE_LIMITS; when a rule cannot be sure it
lowers confidence instead of guessing.
"""

import re

from engine.codebase.mapper import PIPELINES, TRANSFORMERS

TEST_NAME = re.compile(r'(^|_)(test|tst|val|valid|validation|holdout|dev)(_|$|\d)', re.I)
TARGET_NAME = re.compile(r'^(y|y_all|y_full|target|labels?|outcome)$', re.I)
FEATURE_NAME = re.compile(r'^(x|x_all|x_full|features?|feature_cols|feature_columns|cols|columns|'
                          r'predictors|inputs|feature_list|feature_names|used_features)$', re.I)
TIME_HINTS = re.compile(r'(date|time|timestamp|month|year|day|period)', re.I)
SUPPRESS = re.compile(r'#\s*feynml:\s*ignore\[([A-Z0-9, ]+)\]')

RULES = {
    'R1': 'Preprocessing fitted before the train/test split',
    'R2': 'fit called on test or validation data',
    'R3': 'Target column used as a feature',
    'R4': 'Training preprocessing missing from serving code',
    'R5': 'Train/test split is not reproducible or ignores time order',
    'R6': 'Unpinned or missing library versions',
    'R7': 'Model saved without its fitted preprocessing',
}
RULE_LIMITS = {
    'R1': 'Follows data through simple assignments in one file; misses flows through functions or other files.',
    'R2': 'Relies on variable names that contain test/val; a test set called "df2" is not seen.',
    'R3': 'Needs the target to be selected with a literal column name, e.g. df["target"].',
    'R4': 'Compares files by role; a serving file that calls preprocessing in another module may be flagged.',
    'R5': 'Only sklearn train_test_split; time order is inferred from column names (low confidence).',
    'R6': 'Only requirements*.txt files; pyproject.toml and conda files are not read.',
    'R7': 'Only objects saved in the same file as the fit.',
}
SEVERITY_ORDER = {'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}


def run_rules(project):
    findings = []
    py_files = {p: i for p, i in project['files'].items() if not i.get('syntax_error')}
    for path, info in py_files.items():
        if info.get('role') == 'test':
            continue
        findings += _r1_fit_before_split(path, info)
        findings += _r2_fit_on_test(path, info)
        findings += _r3_target_in_features(path, info)
        findings += _r5_split(path, info)
        findings += _r7_saved_without_preprocessing(path, info)
    findings += _r4_train_serve_skew(py_files)
    findings += _r6_requirements(project)
    findings = [f for f in findings if not _suppressed(project, f)]
    findings.sort(key=lambda f: (-SEVERITY_ORDER[f['severity']], f['file'], f['line'] or 0))
    return findings


def _finding(rule_id, path, info, line, severity, explanation, fix, confidence, meta=None):
    return {'rule_id': rule_id, 'title': RULES[rule_id], 'file': path, 'line': line,
            'severity': severity, 'evidence': source_line(info, line),
            'explanation': explanation, 'suggested_fix': fix,
            'confidence': round(confidence, 2), 'source': 'rule', 'meta': meta or {}}


def source_line(info, line):
    if not info or not line:
        return ''
    lines = info.get('source', '').splitlines()
    return lines[line - 1].strip() if 0 < line <= len(lines) else ''


def _suppressed(project, finding):
    match = SUPPRESS.search(source_line(project['files'].get(finding['file']), finding['line']))
    return bool(match) and finding['rule_id'] in {r.strip() for r in match.group(1).split(',')}


def _is_transformer(info, var):
    kind = (info['var_types'].get(var) or '').split('.')[-1]
    return kind in TRANSFORMERS


def _is_pipeline(info, var):
    kind = (info['var_types'].get(var) or '').split('.')[-1]
    return kind in PIPELINES


def _fit_events(info):
    for event in info['events']:
        if event.get('method') in ('fit', 'fit_transform') and event.get('receiver'):
            yield event


def _splits(info):
    return [e for e in info['events'] if (e.get('func') or '').split('.')[-1] == 'train_test_split']


# R1 ─────────────────────────────────────────────────────────────────────────

def _r1_fit_before_split(path, info):
    splits = _splits(info)
    if not splits:
        return []
    findings = []
    for fit in _fit_events(info):
        receiver = fit['receiver']
        if not _is_transformer(info, receiver) or _is_pipeline(info, receiver):
            continue
        data = fit['arg_names'][:1]
        if not data or TEST_NAME.search(data[0]) or re.search(r'train', data[0], re.I):
            continue
        # Everything derived from the fitted data after the fit.
        derived = set(data) | set(fit['targets'] if fit['type'] == 'assign' else [])
        for event in info['events']:
            if event['line'] <= fit['line'] or event['type'] != 'assign':
                continue
            if set(event.get('arg_names', [])) & derived or event.get('alias_of') in derived:
                derived |= set(event['targets'])
        later = [s for s in splits if s['line'] > fit['line'] and set(s['arg_names']) & derived]
        if later:
            findings.append(_finding(
                'R1', path, info, fit['line'], 'HIGH',
                f'{receiver} is fitted on "{data[0]}" before train_test_split (line {later[0]["line"]}). '
                'Statistics of the test rows leak into training, so the test score is optimistic.',
                'Split first, then fit the transformer on the training rows only '
                '(or put it in a sklearn Pipeline).', 0.9, {'receiver': receiver}))
    return findings


# R2 ─────────────────────────────────────────────────────────────────────────

def _r2_fit_on_test(path, info):
    findings = []
    for fit in _fit_events(info):
        data = fit['arg_names'][:1]
        if data and TEST_NAME.search(data[0].split('.')[-1]):
            findings.append(_finding(
                'R2', path, info, fit['line'], 'HIGH',
                f'{fit["receiver"]}.{fit["method"]} is called on "{data[0]}". Fitting on test or '
                'validation data makes the evaluation meaningless.',
                'Fit on the training data only; call transform/predict on the test data.', 0.85))
    return findings


# R3 ─────────────────────────────────────────────────────────────────────────

def _target_columns(info):
    """Target column names: from y = df["col"], df.pop("col") or TARGET = "col"."""
    targets = {}
    for event in info['events']:
        if event['type'] != 'assign':
            continue
        name = event['targets'][0] if event['targets'] else ''
        if not TARGET_NAME.match(name.split('.')[-1]) and not re.match(r'^(TARGET|LABEL)(_COL(UMN)?)?$', name):
            continue
        columns = event.get('columns') or (event.get('arg_strings') if event.get('method') == 'pop' else [])
        if not columns and re.match(r'^(TARGET|LABEL)', name):
            columns = event.get('literal') or []
        for column in columns[:1]:
            targets[column] = (event, event.get('subscript_of') or event.get('receiver'))
    return targets


def _r3_target_in_features(path, info):
    findings = []
    for column, (target_event, frame) in _target_columns(info).items():
        for event in info['events']:
            if event['type'] != 'assign' or event is target_event:
                continue
            name = (event['targets'] or [''])[0]
            if not FEATURE_NAME.match(name.split('.')[-1]):
                continue
            listed = (event.get('literal') or []) + (event.get('columns') or [])
            if column in listed:
                findings.append(_finding(
                    'R3', path, info, event['line'], 'CRITICAL',
                    f'The target "{column}" is in the feature list "{name}". The model is given the answer.',
                    f'Remove "{column}" from the features.', 0.95, {'target': column}))
            elif (event.get('method') == 'drop' and frame and event.get('receiver') == frame
                  and column not in event['arg_strings'] + sum(event['kwarg_strings'].values(), [])):
                findings.append(_finding(
                    'R3', path, info, event['line'], 'CRITICAL',
                    f'"{name}" is built by dropping columns from {frame}, but the target "{column}" '
                    'is not dropped, so it stays in the features.',
                    f'Add "{column}" to the dropped columns.', 0.8, {'target': column}))
            elif event.get('alias_of') and event['alias_of'] == frame:
                findings.append(_finding(
                    'R3', path, info, event['line'], 'CRITICAL',
                    f'"{name}" is the whole {frame} table, which still contains the target "{column}".',
                    f'Use {frame}.drop(columns=["{column}"]).', 0.7, {'target': column}))
    return findings


# R4 ─────────────────────────────────────────────────────────────────────────

def _r4_train_serve_skew(files):
    trained = {}
    for path, info in files.items():
        if info.get('role') in ('training', 'preprocessing'):
            for fit in _fit_events(info):
                if _is_transformer(info, fit['receiver']):
                    trained.setdefault(info['var_types'][fit['receiver']].split('.')[-1], path)
    if not trained:
        return []
    findings = []
    for path, info in files.items():
        if info.get('role') != 'serving':
            continue
        calls = sorted(info['method_calls'], key=lambda c: c['line'])
        predicts = [c for c in calls if c['method'] in ('predict', 'predict_proba')]
        transforms = [c for c in calls if c['method'] == 'transform']
        if predicts and not transforms:
            names = ', '.join(sorted(trained))
            findings.append(_finding(
                'R4', path, info, predicts[0]['line'], 'HIGH',
                f'Training applies {names} ({trained[sorted(trained)[0]]}), but this serving code '
                'predicts on raw input without any transform. Production inputs are not scaled '
                'or encoded the way the model expects.',
                'Load the fitted preprocessing and call transform before predict, '
                'or save a single Pipeline and load that.', 0.75))
    return findings


# R5 ─────────────────────────────────────────────────────────────────────────

def _r5_split(path, info):
    findings = []
    time_like = [s for s in info['strings'] if TIME_HINTS.search(s) and len(s) <= 40]
    for split in _splits(info):
        kwargs = split['kwargs']
        if kwargs.get('shuffle') == 'False':
            continue
        if time_like and any(e.get('method') == 'sort_values' for e in info['events']):
            findings.append(_finding(
                'R5', path, info, split['line'], 'MEDIUM',
                f'The data is sorted by a time-like column ({time_like[0]}) but split randomly, '
                'so the model is tested on rows from its own training period.',
                'Use a time-based split (train on earlier rows, test on later ones), '
                'e.g. shuffle=False or TimeSeriesSplit.', 0.5, {'time_ordered': True}))
        elif 'random_state' not in kwargs:
            findings.append(_finding(
                'R5', path, info, split['line'], 'LOW',
                'train_test_split has no random_state, so every run uses a different split and '
                'results cannot be reproduced.',
                'Pass random_state=<fixed number>.', 0.9, {'time_ordered': False}))
    return findings


# R6 ─────────────────────────────────────────────────────────────────────────

def _third_party_imports(project):
    local = {p.split('/')[-1][:-3] for p in project['files'] if p.endswith('.py')}
    local |= {p.split('/')[0] for p in project['files'] if '/' in p}
    names = set()
    for info in project['files'].values():
        for imp in info['imports']:
            top = imp['module'].lstrip('.').split('.')[0]
            if top and not imp['module'].startswith('.') and top not in local:
                names.add(top)
    import sys
    return {n for n in names if n not in sys.stdlib_module_names and n != '__future__'}


def _r6_requirements(project):
    findings = []
    third_party = _third_party_imports(project)
    if not project['requirements']:
        if third_party:
            findings.append({
                'rule_id': 'R6', 'title': RULES['R6'], 'file': '', 'line': None, 'severity': 'LOW',
                'evidence': '', 'source': 'rule', 'confidence': 0.8,
                'explanation': f'The project imports {", ".join(sorted(third_party)[:6])} but has no '
                               'requirements file, so its environment cannot be reproduced.',
                'suggested_fix': 'Add requirements.txt with exact versions (pip freeze).'})
        return findings
    for req in project['requirements']:
        loose = [p for p in req['packages'] if not p['pinned']]
        if loose:
            findings.append({
                'rule_id': 'R6', 'title': RULES['R6'], 'file': req['file'], 'line': loose[0]['line'],
                'severity': 'LOW', 'source': 'rule', 'confidence': 0.95,
                'evidence': ', '.join(p['name'] + p['spec'] for p in loose[:8]),
                'explanation': f'{len(loose)} package(s) are not pinned to an exact version '
                               f'({", ".join(p["name"] for p in loose[:5])}). A new release can '
                               'change results or break the model file.',
                'suggested_fix': 'Pin exact versions, e.g. scikit-learn==1.5.2.'})
    return findings


# R7 ─────────────────────────────────────────────────────────────────────────

def _r7_saved_without_preprocessing(path, info):
    fitted = {f['receiver'] for f in _fit_events(info)}
    preprocessors = {v for v in fitted if _is_transformer(info, v) and not _is_pipeline(info, v)}
    if not preprocessors:
        return []
    saves = [e for e in info['events']
             if (e.get('func') or '').split('.')[-1] == 'dump' or
             (e.get('func') or '') in ('torch.save',) or e.get('method') == 'save_model']
    if not saves:
        return []
    saved = set()
    for save in saves:
        saved |= set(save.get('nested_names', [])) | set(save.get('arg_names', []))
    missing = sorted(preprocessors - saved)
    model_saved = any(v in saved for v in fitted - preprocessors)
    if missing and model_saved:
        return [_finding(
            'R7', path, info, saves[0]['line'], 'MEDIUM',
            f'The model is saved, but the fitted {", ".join(missing)} is not. Serving code cannot '
            'reproduce the training preprocessing.',
            f'Save {missing[0]} too (or save one Pipeline that contains it).', 0.8, {'missing': missing[0]})]
    return []
