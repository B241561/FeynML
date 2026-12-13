"""
Find the project files most relevant to a pasted traceback or problem text.

    ranked = locate(project, text, top_n=5)
    ranked['files'] -> [{'file', 'score', 'reasons': [...]}]

Frames from installed libraries (site-packages, the Python install) are kept as
context but never ranked. Paths that do not match the zip layout are matched by
their longest common path suffix; ties are reported as ambiguous, not guessed.
"""

import re

FRAME = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>[^\n]+))?')
ERROR_LINE = re.compile(r'^(?P<type>[A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit))\s*:?\s*(?P<msg>.*)$')
LIBRARY_PATH = re.compile(r'(site-packages|dist-packages|[/\\]lib[/\\]python\d|[/\\]Lib[/\\]|<frozen|<string>|<stdin>)')
QUOTED = re.compile(r"""['"]([A-Za-z_][\w .-]{0,60})['"]""")
CLASS_NAME = re.compile(r'\b([A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)\b')

KNOWN_MESSAGES = [
    (re.compile(r'Input (X )?contains NaN|missing values', re.I), ['preprocessing', 'serving']),
    (re.compile(r'could not convert string to float', re.I), ['preprocessing']),
    (re.compile(r'X has \d+ features, but \w+ is expecting \d+', re.I), ['serving', 'preprocessing']),
    (re.compile(r'inconsistent numbers of samples', re.I), ['preprocessing', 'training']),
    (re.compile(r'unseen labels|Found unknown categories', re.I), ['serving', 'preprocessing']),
    (re.compile(r'feature names (should match|unseen at fit)', re.I), ['serving', 'preprocessing']),
]
DESCRIPTION_ROLES = [
    (re.compile(r'production|serving|deploy|predict|inference|live|api', re.I), ['serving', 'preprocessing', 'training']),
    (re.compile(r'accuracy|score|metric|auc|f1|overfit|too good|leak', re.I), ['training', 'evaluation', 'preprocessing']),
    (re.compile(r'nan|missing|null|encod|scal|categor|dtype', re.I), ['preprocessing', 'serving']),
    (re.compile(r'slow|memory|crash|hang', re.I), ['training', 'preprocessing']),
]
SCORE_FRAME, SCORE_IMPORT, SCORE_SYMBOL, SCORE_ROLE = 100, 40, 20, 10


def parse_traceback(text):
    """Return {'frames': [...], 'library_frames': [...], 'error_type', 'message'}."""
    frames, library = [], []
    for match in FRAME.finditer(text or ''):
        frame = {'path': match.group('file').strip(), 'line': int(match.group('line')),
                 'function': (match.group('func') or '').strip()}
        (library if LIBRARY_PATH.search(frame['path']) else frames).append(frame)
    error_type = message = None
    for line in reversed((text or '').strip().splitlines()):
        match = ERROR_LINE.match(line.strip())
        if match:
            error_type, message = match.group('type'), match.group('msg').strip()
            break
    return {'frames': frames, 'library_frames': library, 'error_type': error_type, 'message': message}


def match_path(project_files, path):
    """Project file whose path best matches `path`: (file, ambiguous_candidates)."""
    parts = [p for p in re.split(r'[\\/]+', path) if p]
    best, best_len = [], 0
    for candidate in project_files:
        cparts = candidate.split('/')
        common = 0
        while common < min(len(parts), len(cparts)) and parts[-1 - common] == cparts[-1 - common]:
            common += 1
        if common > best_len:
            best, best_len = [candidate], common
        elif common == best_len and common:
            best.append(candidate)
    if not best_len:
        return None, []
    return (best[0], []) if len(best) == 1 else (None, sorted(best))


def _module_file(project_files, module):
    """File for an import like 'utils.helpers' or '.helpers'."""
    tail = module.lstrip('.').replace('.', '/')
    if not tail:
        return None
    for suffix in (tail + '.py', tail + '/__init__.py'):
        hits = [f for f in project_files if f == suffix or f.endswith('/' + suffix)]
        if len(hits) == 1:
            return hits[0]
    return None


def locate(project, text, top_n=5):
    files = project['files']
    scores, reasons = {}, {}

    def add(path, points, reason):
        scores[path] = scores.get(path, 0) + points
        reasons.setdefault(path, []).append(reason)

    parsed = parse_traceback(text)
    ambiguous = []
    for rank, frame in enumerate(reversed(parsed['frames'])):
        path, candidates = match_path(files, frame['path'])
        if candidates:
            ambiguous.append({'path': frame['path'], 'candidates': candidates})
            continue
        if path:
            add(path, max(SCORE_FRAME - 10 * rank, 30),
                f'traceback frame line {frame["line"]} in {frame["function"] or "?"}')
    for path in list(scores):
        for imp in files[path]['imports']:
            names = [imp['module']] + ([f"{imp['module']}.{imp['name']}"] if imp['name'] else [])
            for target in {_module_file(files, n) for n in names} - {None, path}:
                add(target, SCORE_IMPORT, f'imported by {path}')

    message = ' '.join(filter(None, [parsed['error_type'], parsed['message']])) or (text or '')
    symbols = set(QUOTED.findall(message)) | set(CLASS_NAME.findall(message))
    for symbol in sorted(symbols):
        for path, info in files.items():
            if symbol in info.get('strings', []) or re.search(r'\b%s\b' % re.escape(symbol), info.get('source', '')):
                add(path, SCORE_SYMBOL, f'mentions "{symbol}" from the error')

    roles = []
    for pattern, wanted in KNOWN_MESSAGES + ([] if parsed['frames'] else DESCRIPTION_ROLES):
        if pattern.search(text or ''):
            roles += [r for r in wanted if r not in roles]
    for weight, role in zip(range(len(roles), 0, -1), roles):
        for path, info in files.items():
            if info.get('role') == role:
                add(path, SCORE_ROLE * weight, f'{role} code, which matches the description')

    ranked = sorted(scores, key=lambda p: (-scores[p], p))[:top_n]
    return {'files': [{'file': p, 'score': scores[p], 'reasons': reasons[p]} for p in ranked],
            'traceback': parsed, 'ambiguous': ambiguous,
            'status': 'ok' if ranked else 'no match'}
