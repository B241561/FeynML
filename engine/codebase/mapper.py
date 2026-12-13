"""
Static map of an ingested project, built with Python's ast module only.

Nothing from the project is imported or executed. Every .py file and the code
cells of every .ipynb file are parsed into a JSON-serializable structure that
the rule engine, the error locator and the investigator read.

    project = map_project(root, files)      # files: relative paths from ingest
"""

import ast
import json
import os
import re

MAX_PARSE_BYTES = 1024 * 1024      # larger sources are recorded, not parsed
ML_LIBRARIES = {'sklearn', 'pandas', 'numpy', 'torch', 'xgboost', 'lightgbm',
                'joblib', 'pickle', 'tensorflow', 'keras', 'catboost'}
TRANSFORMERS = {
    'StandardScaler', 'MinMaxScaler', 'RobustScaler', 'MaxAbsScaler', 'Normalizer',
    'OneHotEncoder', 'OrdinalEncoder', 'TargetEncoder', 'SimpleImputer', 'KNNImputer',
    'IterativeImputer', 'PCA', 'TruncatedSVD', 'PolynomialFeatures', 'QuantileTransformer',
    'PowerTransformer', 'TfidfVectorizer', 'CountVectorizer', 'KBinsDiscretizer',
    'SelectKBest', 'VarianceThreshold', 'ColumnTransformer',
}
PIPELINES = {'Pipeline', 'make_pipeline', 'ColumnTransformer', 'make_column_transformer'}
SAVE_FUNCS = {'joblib.dump', 'pickle.dump', 'torch.save', 'dump'}
LOAD_FUNCS = {'joblib.load', 'pickle.load', 'torch.load', 'load'}
_REQ_LINE = re.compile(r'^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*?)\s*(#.*)?$')
_MAGIC = re.compile(r'^\s*[%!]')


def map_project(root, files):
    """Return {'files': {path: info}, 'requirements': [...], 'errors': [...]}."""
    project = {'files': {}, 'requirements': [], 'errors': []}
    for rel in sorted(files):
        path = os.path.join(root, *rel.split('/'))
        lower = rel.lower()
        try:
            if lower.endswith('.py'):
                project['files'][rel] = _map_source(_read(path), rel, 'python')
            elif lower.endswith('.ipynb'):
                source, cells = _notebook_source(_read(path))
                info = _map_source(source, rel, 'notebook')
                info['cells'] = cells
                project['files'][rel] = info
            elif re.match(r'(.*/)?requirements[^/]*\.txt$', lower):
                project['requirements'].append(_parse_requirements(_read(path), rel))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            project['errors'].append({'file': rel, 'error': f'{type(exc).__name__}: {exc}'})
    for rel, info in project['files'].items():
        info['role'], info['role_reasons'] = _guess_role(rel, info)
    return project


def notebook_location(info, line):
    """Map a line of a notebook's combined source to (cell index, line in cell)."""
    for cell in reversed(info.get('cells', [])):
        if line >= cell['start_line']:
            return cell['index'], line - cell['start_line'] + 1
    return None, line


def _read(path):
    with open(path, 'rb') as handle:
        return handle.read().decode('utf-8', errors='replace')


def _notebook_source(text):
    """Concatenate code cells; magics become comments so line numbers hold."""
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'invalid notebook JSON: {exc.msg}') from None
    lines, cells = [], []
    for index, cell in enumerate(notebook.get('cells', []) if isinstance(notebook, dict) else []):
        if not isinstance(cell, dict) or cell.get('cell_type') != 'code':
            continue
        source = cell.get('source', '')
        source = ''.join(source) if isinstance(source, list) else str(source)
        cells.append({'index': index, 'start_line': len(lines) + 1})
        for line in source.splitlines():
            lines.append('# ' + line if _MAGIC.match(line) else line)
        lines.append('')
    return '\n'.join(lines), cells


# ── Python source ──────────────────────────────────────────────────────────

def _map_source(source, rel, kind):
    info = {'kind': kind, 'source': source, 'lines': source.count('\n') + 1,
            'imports': [], 'aliases': {}, 'classes': [], 'functions': [],
            'ml_calls': [], 'method_calls': [], 'events': [], 'var_types': {}, 'strings': [],
            'syntax_error': None}
    if len(source.encode('utf-8', errors='replace')) > MAX_PARSE_BYTES:
        info['syntax_error'] = {'line': None, 'message': 'file too large to parse'}
        return info
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        info['syntax_error'] = {'line': getattr(exc, 'lineno', None), 'message': str(exc)}
        return info
    _Visitor(info).visit(tree)
    info['events'].sort(key=lambda e: (e['line'], e.get('col', 0)))
    info['strings'] = sorted(set(info['strings']))
    return info


def _name(node):
    """Dotted name of a Name/Attribute chain, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return '.'.join(reversed(parts))
    return None


def _strings(node):
    """String literals directly in a list/tuple/set literal or a single string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _arg_repr(node):
    name = _name(node)
    if name:
        return name
    try:
        return ast.unparse(node)[:200]
    except Exception:
        return '?'


class _Visitor(ast.NodeVisitor):
    def __init__(self, info):
        self.info = info

    def resolve(self, dotted):
        if not dotted:
            return None
        head, _, rest = dotted.partition('.')
        full = self.info['aliases'].get(head)
        if full:
            return f'{full}.{rest}' if rest else full
        return dotted

    # imports
    def visit_Import(self, node):
        for alias in node.names:
            local = alias.asname or alias.name.split('.')[0]
            self.info['aliases'][local] = alias.name if alias.asname else alias.name.split('.')[0]
            self.info['imports'].append({'module': alias.name, 'name': None,
                                         'alias': alias.asname, 'line': node.lineno})

    def visit_ImportFrom(self, node):
        module = ('.' * node.level) + (node.module or '')
        for alias in node.names:
            local = alias.asname or alias.name
            self.info['aliases'][local] = f'{module}.{alias.name}'.lstrip('.')
            self.info['imports'].append({'module': module, 'name': alias.name,
                                         'alias': alias.asname, 'line': node.lineno})

    def visit_ClassDef(self, node):
        self.info['classes'].append({'name': node.name, 'line': node.lineno,
                                     'end_line': getattr(node, 'end_lineno', node.lineno)})
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.info['functions'].append({'name': node.name, 'line': node.lineno,
                                       'end_line': getattr(node, 'end_lineno', node.lineno)})
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Constant(self, node):
        if isinstance(node.value, str) and 0 < len(node.value) <= 80:
            self.info['strings'].append(node.value)

    # assignments and calls
    def visit_Assign(self, node):
        targets = []
        for target in node.targets:
            if isinstance(target, (ast.Tuple, ast.List)):
                targets.extend(_name(e) or '?' for e in target.elts)
            else:
                targets.append(_name(target) or _arg_repr(target))
        self._assignment(targets, node.value, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self._assignment([_name(node.target) or '?'], node.value, node.lineno)
        self.generic_visit(node)

    def _assignment(self, targets, value, line):
        event = {'type': 'assign', 'targets': targets, 'line': line}
        if isinstance(value, ast.Call):
            func = self.resolve(_name(value.func))
            event.update(self._call_details(value, func))
            short = (func or '').split('.')[-1]
            for target in targets:
                if short and short[:1].isupper() or short in PIPELINES:
                    self.info['var_types'][target] = func
            if isinstance(value.func, ast.Attribute):
                event['receiver'] = self._receiver(value.func.value)
                event['method'] = value.func.attr
        elif isinstance(value, ast.Subscript):
            event['subscript_of'] = _name(value.value)
            event['columns'] = _strings(value.slice)
        elif isinstance(value, (ast.List, ast.Tuple)):
            event['literal'] = _strings(value)
        elif isinstance(value, ast.Name):
            event['alias_of'] = value.id
            if value.id in self.info['var_types']:
                for target in targets:
                    self.info['var_types'][target] = self.info['var_types'][value.id]
        elif isinstance(value, ast.Constant) and isinstance(value.value, str):
            event['literal'] = [value.value]
        self.info['events'].append(event)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call):
            func = self.resolve(_name(node.value.func))
            event = {'type': 'call', 'line': node.lineno}
            event.update(self._call_details(node.value, func))
            if isinstance(node.value.func, ast.Attribute):
                event['receiver'] = self._receiver(node.value.func.value)
                event['method'] = node.value.func.attr
            self.info['events'].append(event)
        self.generic_visit(node)

    def _receiver(self, node):
        """Receiver name; an inline constructor like StandardScaler() becomes 'StandardScaler()'."""
        if isinstance(node, ast.Call):
            func = self.resolve(_name(node.func))
            if func and func.split('.')[-1][:1].isupper():
                label = func.split('.')[-1] + '()'
                self.info['var_types'].setdefault(label, func)
                return label
            return None
        return _name(node)

    def visit_Call(self, node):
        func = self.resolve(_name(node.func))
        if func and func.split('.')[0] in ML_LIBRARIES:
            self.info['ml_calls'].append({'call': func, 'line': node.lineno})
        if isinstance(node.func, ast.Attribute):
            self.info['method_calls'].append({'receiver': _name(node.func.value),
                                              'method': node.func.attr, 'line': node.lineno})
        self.generic_visit(node)

    def _call_details(self, call, func):
        details = {'func': func, 'col': call.col_offset,
                   'args': [_arg_repr(a) for a in call.args],
                   'arg_names': [n for n in (_name(a) for a in call.args) if n],
                   'arg_strings': [s for a in call.args for s in _strings(a)],
                   'kwargs': {k.arg: _arg_repr(k.value) for k in call.keywords if k.arg},
                   'kwarg_strings': {k.arg: _strings(k.value) for k in call.keywords if k.arg}}
        # names inside container arguments, e.g. dump({'model': m, 'scaler': s}, ...)
        nested = set()
        for arg in call.args:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Name):
                    nested.add(sub.id)
        details['nested_names'] = sorted(nested)
        return details


# ── Requirements and roles ─────────────────────────────────────────────────

def _parse_requirements(text, rel):
    packages = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(('#', '-', 'git+', 'http')):
            continue
        match = _REQ_LINE.match(line)
        if not match:
            continue
        spec = (match.group(3) or '').split(';')[0].strip()
        packages.append({'name': match.group(1), 'spec': spec, 'line': number,
                         'pinned': spec.startswith(('==', '==='))})
    return {'file': rel, 'packages': packages}


_ROLE_NAMES = [
    ('test', r'(^|/)(tests?/|test_[^/]*$|[^/]*_test\.py$|conftest\.py$)'),
    ('serving', r'(predict|serve|serving|inference|api|app|deploy)[^/]*\.(py|ipynb)$'),
    ('training', r'(train|fit|model)[^/]*\.(py|ipynb)$'),
    ('evaluation', r'(eval|evaluate|metrics|score|validation)[^/]*\.(py|ipynb)$'),
    ('preprocessing', r'(preprocess|prep|clean|feature|transform|etl|data)[^/]*\.(py|ipynb)$'),
    ('config', r'(config|settings|constants|params)[^/]*\.(py|ipynb)$'),
]


def _guess_role(rel, info):
    lower = rel.lower()
    for role, pattern in _ROLE_NAMES:
        if re.search(pattern, lower):
            return role, [f'file name matches "{role}"']
    calls = [c['method'] for c in info['method_calls']] + [
        (e.get('func') or '').split('.')[-1] for e in info['events']]
    modules = {i['module'].split('.')[0] for i in info['imports']}
    if modules & {'flask', 'fastapi', 'streamlit'}:
        return 'serving', ['imports a web framework']
    if any(c in ('predict', 'predict_proba') for c in calls) and any(
            (e.get('func') or '') in LOAD_FUNCS for e in info['events']):
        return 'serving', ['loads a saved model and calls predict']
    if 'fit' in calls:
        return 'training', ['calls fit']
    if any(c.startswith('sklearn.metrics') for c in (m['call'] for m in info['ml_calls'])):
        return 'evaluation', ['uses sklearn.metrics']
    if any(c in ('fit_transform', 'transform', 'fillna', 'get_dummies', 'dropna') for c in calls):
        return 'preprocessing', ['transforms data']
    if info['events'] and all(e['type'] == 'assign' and 'func' not in e for e in info['events']):
        return 'config', ['only constant assignments']
    return 'other', ['no clear signal']
