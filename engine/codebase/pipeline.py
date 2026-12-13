"""
One entry point for the Codebase Investigator, shared by the web route and the CLI.

    report = analyze_zip(path, problem_text, use_llm=False)
    report = analyze_source(code, problem_text, filename='pasted.py')

The returned dict never contains project source, only line-level evidence,
so it is safe to render or export. Nothing is written outside a temp dir.
"""

import os
import tempfile

from engine.codebase import ingest
from engine.codebase.error_locator import locate
from engine.codebase.investigator import investigate
from engine.codebase.mapper import map_project
from engine.codebase.rules import SEVERITY_ORDER, run_rules

MAX_PASTE_BYTES = 512 * 1024
LIMITS = {
    'zip_mb': ingest.MAX_ZIP_BYTES // (1024 * 1024),
    'total_mb': ingest.MAX_TOTAL_BYTES // (1024 * 1024),
    'files': ingest.MAX_FILE_COUNT,
    'file_mb': ingest.MAX_FILE_BYTES // (1024 * 1024),
    'paste_kb': MAX_PASTE_BYTES // 1024,
}


def analyze_zip(zip_path, problem='', use_llm=False, llm=None):
    with ingest.ingest_zip(zip_path) as result:
        if not result.ok:
            return _empty(errors=result.errors, skipped=result.skipped)
        return _analyze(result.root, result.kept, result.skipped, problem, use_llm, llm)


def analyze_source(code, problem='', filename='pasted.py', use_llm=False, llm=None):
    data = (code or '').encode('utf-8', errors='replace')
    if not data.strip():
        return _empty(errors=['No code was provided.'])
    if len(data) > MAX_PASTE_BYTES:
        return _empty(errors=[f'Pasted code is larger than {LIMITS["paste_kb"]} KB. Upload a zip instead.'])
    name = filename if filename.endswith(('.py', '.ipynb')) else 'pasted.py'
    with tempfile.TemporaryDirectory(prefix='feynml_paste_') as root:
        with open(os.path.join(root, name), 'wb') as handle:
            handle.write(data)
        return _analyze(root, [name], [], problem, use_llm, llm)


def analyze_directory(root, problem='', use_llm=False, llm=None, exclude_dirs=ingest.SKIP_DIRS):
    """For the CLI: analyse a checkout in place (it is the user's own code)."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in exclude_dirs and not d.startswith('.'))
        for name in sorted(filenames):
            if name.endswith(('.py', '.ipynb')) or (name.startswith('requirements') and name.endswith('.txt')):
                path = os.path.join(dirpath, name)
                if os.path.getsize(path) <= ingest.MAX_FILE_BYTES and not os.path.islink(path):
                    files.append(os.path.relpath(path, root).replace(os.sep, '/'))
        if len(files) >= ingest.MAX_FILE_COUNT:
            break
    return _analyze(root, files[:ingest.MAX_FILE_COUNT], [], problem, use_llm, llm)


def _analyze(root, kept, skipped, problem, use_llm, llm):
    project = map_project(root, kept)
    findings = run_rules(project)
    ranked = locate(project, problem) if (problem or '').strip() else {'files': [], 'ambiguous': [], 'status': 'no problem text'}
    result = investigate(project, findings, ranked, problem, use_llm=use_llm, llm=llm)
    result['findings'].sort(key=lambda f: (f.get('source') != 'rule', -SEVERITY_ORDER.get(f['severity'], 0),
                                           f['file'], f['line']))
    return {
        'findings': result['findings'],
        'unverified': result['unverified'],
        'insufficient_evidence': result['insufficient_evidence'],
        'llm_status': result['llm_status'],
        'note': result['note'],
        'sent_files': result['sent_files'],
        'ranked_files': ranked['files'],
        'ambiguous': ranked.get('ambiguous', []),
        'files_analyzed': sorted(project['files']),
        'syntax_errors': [{'file': p, 'error': i['syntax_error']} for p, i in project['files'].items()
                          if i.get('syntax_error')],
        'read_errors': project['errors'],
        'skipped': skipped,
        'errors': [],
        'limits': LIMITS,
    }


def _empty(errors=(), skipped=()):
    return {'findings': [], 'unverified': [], 'insufficient_evidence': False, 'llm_status': 'skipped',
            'note': '', 'sent_files': [], 'ranked_files': [], 'ambiguous': [], 'files_analyzed': [],
            'syntax_errors': [], 'read_errors': [], 'skipped': list(skipped), 'errors': list(errors),
            'limits': LIMITS}
