"""
feynml-check: run the Codebase Investigator rules from a terminal or CI.

    python -m engine.codebase.cli PATH [--format md|json|sarif] [--fail-on LOW|MEDIUM|HIGH|CRITICAL]
                                       [--ignore R5,R6] [--output FILE] [--problem TEXT]

PATH is a project folder or a .zip. Static analysis only: nothing is imported
or executed, and no network is used (the AI review is not available here).

Exit codes:
  0  no finding at or above --fail-on
  1  at least one finding at or above --fail-on
  2  usage error, unreadable path or rejected archive

Inline suppression in code: `# feynml: ignore[R1]` on the flagged line.
This module must not import Flask (tested).
"""

import argparse
import json
import os
import sys

from engine.codebase.pipeline import analyze_directory, analyze_zip
from engine.codebase.rules import RULE_LIMITS, RULES, SEVERITY_ORDER

SARIF_LEVEL = {'CRITICAL': 'error', 'HIGH': 'error', 'MEDIUM': 'warning', 'LOW': 'note'}
TOOL_URL = 'https://github.com/B241561/FeynML'


def _version():
    """Read webapp/version.py as text: importing the webapp package would load Flask."""
    import re
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'webapp', 'version.py')
    try:
        with open(path, encoding='utf-8') as handle:
            match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", handle.read())
        return match.group(1) if match else 'unknown'
    except OSError:
        return 'unknown'


def to_markdown(report, path):
    lines = [f'# feynml-check: {path}', '',
             f'{len(report["files_analyzed"])} file(s) analysed, {len(report["findings"])} finding(s).', '']
    for f in report['findings']:
        where = f'{f["file"] or "project"}' + (f':{f["line"]}' if f.get('line') else '')
        lines += [f'## {f["severity"]} {f["rule_id"]}: {f["title"]}', '', f'`{where}`', '']
        if f.get('evidence'):
            lines += ['```python', f['evidence'], '```', '']
        lines += [f['explanation'], '', f'**Fix:** {f["suggested_fix"]}', '']
    for s in report['syntax_errors']:
        lines.append(f'- could not parse `{s["file"]}`: {s["error"]["message"]}')
    return '\n'.join(lines).rstrip() + '\n'


def to_sarif(report):
    rules = [{'id': rid, 'name': rid, 'shortDescription': {'text': title},
              'help': {'text': RULE_LIMITS.get(rid, '')}} for rid, title in RULES.items()]
    results = []
    for f in report['findings']:
        result = {'ruleId': f['rule_id'], 'level': SARIF_LEVEL.get(f['severity'], 'warning'),
                  'message': {'text': f'{f["explanation"]} Fix: {f["suggested_fix"]}'},
                  'properties': {'severity': f['severity'], 'confidence': f['confidence']}}
        if f.get('file'):
            location = {'physicalLocation': {'artifactLocation': {'uri': f['file']}}}
            if f.get('line'):
                location['physicalLocation']['region'] = {'startLine': f['line']}
            result['locations'] = [location]
        results.append(result)
    return {'$schema': 'https://json.schemastore.org/sarif-2.1.0.json', 'version': '2.1.0',
            'runs': [{'tool': {'driver': {'name': 'feynml-check', 'version': _version(),
                                          'informationUri': TOOL_URL, 'rules': rules}},
                      'results': results}]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='feynml-check', description='Static checks for ML training/serving code.')
    parser.add_argument('path', help='project folder or .zip')
    parser.add_argument('--format', choices=('md', 'json', 'sarif'), default='md')
    parser.add_argument('--fail-on', choices=tuple(SEVERITY_ORDER), default='HIGH',
                        help='lowest severity that makes the exit code 1 (default HIGH)')
    parser.add_argument('--ignore', default='', help='comma-separated rule ids to skip, e.g. R5,R6')
    parser.add_argument('--output', help='write the report here instead of stdout')
    parser.add_argument('--problem', default='', help='traceback or description, to rank related files')
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    ignored = {r.strip().upper() for r in args.ignore.split(',') if r.strip()}
    unknown = ignored - set(RULES)
    if unknown:
        print(f'feynml-check: unknown rule id(s): {", ".join(sorted(unknown))}', file=sys.stderr)
        return 2
    try:
        if os.path.isdir(args.path):
            report = analyze_directory(args.path, args.problem)
        elif os.path.isfile(args.path) and args.path.lower().endswith('.zip'):
            report = analyze_zip(args.path, args.problem)
        else:
            print(f'feynml-check: {args.path} is not a folder or .zip', file=sys.stderr)
            return 2
    except Exception as exc:
        print(f'feynml-check: failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    if report['errors']:
        print('feynml-check: ' + '; '.join(report['errors']), file=sys.stderr)
        return 2
    report['findings'] = [f for f in report['findings'] if f['rule_id'] not in ignored]
    if args.format == 'md':
        text = to_markdown(report, args.path)
    elif args.format == 'json':
        text = json.dumps({'findings': report['findings'], 'files_analyzed': report['files_analyzed'],
                           'syntax_errors': report['syntax_errors'], 'version': _version()}, indent=2)
    else:
        text = json.dumps(to_sarif(report), indent=2)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(text)
    else:
        sys.stdout.write(text if text.endswith('\n') else text + '\n')
    threshold = SEVERITY_ORDER[args.fail_on]
    return 1 if any(SEVERITY_ORDER.get(f['severity'], 0) >= threshold for f in report['findings']) else 0


if __name__ == '__main__':
    sys.exit(main())
