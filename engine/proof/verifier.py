"""
Check whether a proposed fix really changes a metric: DESKTOP EDITION ONLY.

Contract with the user's script: it writes a JSON object of numbers to the path
in the FEYNML_METRICS_FILE environment variable, e.g.
    json.dump({"test_auc": auc}, open(os.environ["FEYNML_METRICS_FILE"], "w"))

The original and the patched copy each run RUNS_PER_SIDE times. Verdicts:
  verified      metric moved in the good direction by more than the tolerance
  no change     moved by no more than the tolerance
  worse         moved in the bad direction by more than the tolerance
  inconclusive  repeated runs of the same code disagree more than the tolerance
  failed        a run crashed, timed out, or wrote no usable metric
"""

import json
import os
import re
import tempfile

from engine.proof import runner

RUNS_PER_SIDE = 2
DEFAULT_TOLERANCE = 0.005
LEAKAGE_RULES = {'R1', 'R2', 'R3'}
LEAKAGE_NOTE = ('This fix removes leakage, so a LOWER test score is the expected, honest result: '
                'the old score was inflated by information the model will not have in production.')

_HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


class PatchError(ValueError):
    pass


def _clean_path(raw, root):
    path = raw.split('\t')[0].strip()
    if path.startswith(('a/', 'b/')):
        path = path[2:]
    if not path or path == '/dev/null' or os.path.isabs(path) or re.match(r'^[A-Za-z]:', path):
        raise PatchError(f'Patch path "{path}" must be a relative path to an existing file.')
    parts = re.split(r'[\\/]+', path)
    if '..' in parts:
        raise PatchError(f'Patch path "{path}" leaves the project folder.')
    full = os.path.realpath(os.path.join(root, *parts))
    if not full.startswith(os.path.realpath(root) + os.sep):
        raise PatchError(f'Patch path "{path}" leaves the project folder.')
    if os.path.islink(os.path.join(root, *parts)) or not os.path.isfile(full):
        raise PatchError(f'Patch target "{path}" does not exist in the project.')
    return full, '/'.join(parts)


def parse_diff(text):
    """[(old_path, new_path, [hunk, ...])]; hunk = (old_start, [(op, line), ...])."""
    lines = (text or '').replace('\r\n', '\n').split('\n')
    files, i = [], 0
    while i < len(lines):
        if lines[i].startswith('--- ') and i + 1 < len(lines) and lines[i + 1].startswith('+++ '):
            old, new = lines[i][4:], lines[i + 1][4:]
            i += 2
            hunks = []
            while i < len(lines) and lines[i].startswith('@@'):
                match = _HUNK.match(lines[i])
                if not match:
                    raise PatchError(f'Bad hunk header: {lines[i][:80]}')
                old_count = int(match.group(2) or 1)
                new_count = int(match.group(4) or 1)
                start = int(match.group(1))
                i += 1
                body, seen_old, seen_new = [], 0, 0
                while i < len(lines) and (seen_old < old_count or seen_new < new_count):
                    line = lines[i]
                    if line.startswith('\\'):
                        i += 1
                        continue
                    op = line[:1] if line else ' '
                    if op not in ' +-':
                        raise PatchError(f'Unexpected line in hunk: {line[:80]}')
                    body.append((op, line[1:]))
                    seen_old += op in ' -'
                    seen_new += op in ' +'
                    i += 1
                if seen_old != old_count or seen_new != new_count:
                    raise PatchError('Hunk line counts do not match its header.')
                hunks.append((start, body))
            if not hunks:
                raise PatchError('A file in the patch has no hunks.')
            files.append((old, new, hunks))
        else:
            i += 1
    if not files:
        raise PatchError('No unified diff found. Paste the output of "git diff" or "diff -u".')
    return files


def apply_diff(root, text):
    """Apply strictly: every context and removed line must match exactly. Returns changed paths."""
    changed = []
    for old, new, hunks in parse_diff(text):
        full, rel = _clean_path(new if not new.strip().startswith('/dev/null') else old, root)
        if _clean_path(old, root)[0] != full:
            raise PatchError('Renames are not supported.')
        with open(full, encoding='utf-8', newline='') as handle:
            original = handle.read()
        newline = '\r\n' if '\r\n' in original else '\n'
        src = original.replace('\r\n', '\n').split('\n')
        out, cursor = [], 0
        for start, body in hunks:
            index = max(start - 1, 0)
            if index < cursor:
                raise PatchError(f'{rel}: overlapping hunks.')
            out += src[cursor:index]
            cursor = index
            for op, line in body:
                if op in ' -':
                    if cursor >= len(src) or src[cursor] != line:
                        raise PatchError(f'{rel}: line {cursor + 1} does not match the patch context.')
                    cursor += 1
                if op in ' +':
                    out.append(line)
        out += src[cursor:]
        with open(full, 'w', encoding='utf-8', newline='') as handle:
            handle.write(newline.join(out))
        changed.append(rel)
    return changed


def _run_metrics(interpreter, project, script, args, metric, timeout):
    with tempfile.TemporaryDirectory(prefix='feynml_metrics_') as tmp:
        metrics_file = os.path.join(tmp, 'metrics.json')
        result = runner.execute([interpreter, script, *args], cwd=project,
                                env=runner.safe_env({'FEYNML_METRICS_FILE': metrics_file}), timeout=timeout)
        value, problem = None, None
        if result['timed_out']:
            problem = 'timed out'
        elif result['returncode'] != 0:
            problem = f'exited with code {result["returncode"]}'
        else:
            try:
                with open(metrics_file, encoding='utf-8') as handle:
                    data = json.load(handle)
                value = float(data[metric])
                if value != value:   # NaN
                    raise ValueError
            except FileNotFoundError:
                problem = 'did not write FEYNML_METRICS_FILE'
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                problem = f'metric "{metric}" missing or not a number'
    return {'value': value, 'problem': problem, 'seconds': result['seconds'],
            'stderr_tail': result['stderr'][-2000:]}


def verdict(before, after, higher_is_better=True, tolerance=DEFAULT_TOLERANCE):
    runs = before + after
    if any(r['problem'] for r in runs):
        return 'failed'
    b = [r['value'] for r in before]
    a = [r['value'] for r in after]
    if max(b) - min(b) > tolerance or max(a) - min(a) > tolerance:
        return 'inconclusive'
    delta = sum(a) / len(a) - sum(b) / len(b)
    if abs(delta) <= tolerance:
        return 'no change'
    return 'verified' if (delta > 0) == higher_is_better else 'worse'


def verify_fix(token, project_dir, script, diff_text, metric, script_args=(), higher_is_better=True,
               rule_id=None, python=None, tolerance=DEFAULT_TOLERANCE, timeout=runner.DEFAULT_TIMEOUT_SECONDS):
    action = verify_action(project_dir, script, diff_text, metric, script_args)
    runner.consume_confirmation(token, action)
    interpreter = runner.find_user_python(python)
    if os.path.isabs(script) or '..' in re.split(r'[\\/]+', script):
        raise runner.RunRefused('The script must be a path inside the project folder.')
    with tempfile.TemporaryDirectory(prefix='feynml_verify_') as tmp:
        base = runner.copy_project(project_dir, os.path.join(tmp, 'before'))
        patched = runner.copy_project(project_dir, os.path.join(tmp, 'after'))
        changed = apply_diff(patched, diff_text)
        before = [_run_metrics(interpreter, base, script, script_args, metric, timeout) for _ in range(RUNS_PER_SIDE)]
        after = [_run_metrics(interpreter, patched, script, script_args, metric, timeout) for _ in range(RUNS_PER_SIDE)]
    result = {'verdict': verdict(before, after, higher_is_better, tolerance), 'before': before, 'after': after,
              'changed_files': changed, 'metric': metric, 'higher_is_better': higher_is_better,
              'tolerance': tolerance, 'command': [os.path.basename(interpreter), script, *script_args],
              'note': ''}
    if rule_id in LEAKAGE_RULES:
        result['note'] = LEAKAGE_NOTE
    return result


def verify_action(project_dir, script, diff_text, metric, script_args=()):
    return {'kind': 'verify', 'project': os.path.realpath(project_dir), 'script': script,
            'diff': diff_text, 'metric': metric, 'args': list(script_args)}
