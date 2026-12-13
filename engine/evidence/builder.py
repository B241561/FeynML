"""
Build an evidence graph from a saved analysis report and/or a code investigation.

Only explicit matches create edges:
  * a dataset check names a feature                 -> issue  --flags-->      feature
  * a flagged code line quotes that exact feature   -> code   --mentions-->   feature
  * a root-cause entry names a known feature/check  -> root   --refers_to-->  feature
No fuzzy matching, no inferred causality.
"""

import re

from engine.evidence.models import Edge, EvidenceGraph, Node

SLICE_BIN = re.compile(r'_binned$')
STRING_LITERAL = re.compile(r"""(['"])([^'"\n]{1,80})\1""")
MISSING_RATE_FLAG = 0.05


def _f(value, digits=3):
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _sev(value):
    return str(value or 'NONE').upper()


def _feature(graph, name, known):
    known.add(name)
    return graph.add_node(Node(id=f'feature:{name}', kind='feature', label=name))


def _from_report(graph, report, known):
    if not isinstance(report, dict):
        return
    data = report.get('results', report)      # analysis-page reports wrap results

    drift = (data.get('drift') or {}).get('findings') or {}
    for row in drift.get('per_feature', []) or []:
        if row.get('status') not in ('DRIFT', 'WARN'):
            continue
        severity = 'HIGH' if row.get('status') == 'DRIFT' else 'LOW'
        issue = graph.add_node(Node(id=f'issue:drift:{row["feature"]}', kind='issue', source='drift',
                                    label=f'Drift in {row["feature"]}', severity=severity,
                                    facts={'psi': _f(row.get('psi')), 'ks': _f(row.get('ks_stat'))}))
        _feature(graph, row['feature'], known)
        graph.add_edge(Edge(issue.id, f'feature:{row["feature"]}', 'flags',
                            f'PSI={_f(row.get("psi"))}, KS={_f(row.get("ks_stat"))}'))

    leakage = (data.get('leakage') or {}).get('findings') or {}
    for suspect in leakage.get('suspects', []) or []:
        name = suspect.get('feature')
        if not name:
            continue
        issue = graph.add_node(Node(id=f'issue:leakage:{name}', kind='issue', source='leakage',
                                    label=f'Possible leakage: {name}', severity=_sev(suspect.get('severity')),
                                    facts={'leakage_score': _f(suspect.get('score')), 'type': suspect.get('type')}))
        _feature(graph, name, known)
        graph.add_edge(Edge(issue.id, f'feature:{name}', 'flags', f'score={_f(suspect.get("score"))}'))

    missing = (data.get('missing_data') or {}).get('findings') or {}
    for name, rate in (missing.get('missingness_rates') or missing.get('missing_rates') or {}).items():
        if (_f(rate) or 0) >= MISSING_RATE_FLAG:
            issue = graph.add_node(Node(id=f'issue:missing:{name}', kind='issue', source='missing_data',
                                        label=f'Missing values in {name}', severity='MEDIUM',
                                        facts={'missing_rate': _f(rate)}))
            _feature(graph, name, known)
            graph.add_edge(Edge(issue.id, f'feature:{name}', 'flags', f'missing rate={_f(rate)}'))

    fairness = data.get('fairness') or {}
    for axis, details in (fairness.get('per_axis') or {}).items():
        severity = _sev((details or {}).get('severity') if isinstance(details, dict) else None)
        if severity in ('NONE', 'LOW'):
            continue
        facts = {k: _f(details.get(k)) for k in ('demographic_parity_gap', 'dp_gap', 'disparate_impact')
                 if isinstance(details, dict) and details.get(k) is not None}
        issue = graph.add_node(Node(id=f'issue:fairness:{axis}', kind='issue', source='fairness',
                                    label=f'Fairness gap across {axis}', severity=severity, facts=facts))
        _feature(graph, axis, known)
        graph.add_edge(Edge(issue.id, f'feature:{axis}', 'flags', 'fairness axis'))

    slices = (data.get('slice') or {}).get('findings') or {}
    for index, sl in enumerate(slices.get('slices', []) or []):
        if _sev(sl.get('severity')) not in ('HIGH', 'CRITICAL'):
            continue
        issue = graph.add_node(Node(id=f'issue:slice:{index}', kind='issue', source='slice',
                                    label=sl.get('description', f'slice {index}'), severity=_sev(sl.get('severity')),
                                    facts={'slice_loss': _f(sl.get('slice_loss')), 'size': sl.get('size'),
                                           'effect_size': _f(sl.get('effect_size'))}))
        for column in (sl.get('predicate') or {}):
            name = SLICE_BIN.sub('', column)
            _feature(graph, name, known)
            graph.add_edge(Edge(issue.id, f'feature:{name}', 'flags', f'slice predicate on {column}'))

    for key, label in (('calibration', 'Calibration'), ('label_noise', 'Label noise')):
        block = data.get(key) or {}
        severity = _sev(block.get('severity'))
        if severity in ('NONE', 'LOW'):
            continue
        findings = block.get('findings') or block
        facts = {k: _f(findings.get(k)) for k in ('ece', 'brier', 'estimated_noise_fraction', 'num_errors_detected')
                 if findings.get(k) is not None}
        graph.add_node(Node(id=f'issue:{key}', kind='issue', source=key, label=label, severity=severity, facts=facts))

    for index, cause in enumerate((data.get('root_cause') or {}).get('root_causes', []) or []):
        text = str(cause.get('cause', ''))
        node = graph.add_node(Node(id=f'root:{index}', kind='root_cause', label=text, source='root_cause',
                                   severity=_sev(cause.get('severity')),
                                   facts={'score': _f(cause.get('score'))}))
        for name in sorted(known):
            if re.search(r'(?<![\w])' + re.escape(name) + r'(?![\w])', text):
                graph.add_edge(Edge(node.id, f'feature:{name}', 'refers_to', f'"{name}" appears in "{text}"'))
        modules = {m.replace('_engine', '') for m in cause.get('source_modules', []) or []}
        for issue in [n for n in graph.nodes.values() if n.kind == 'issue' and n.source in modules]:
            if any(issue.id.endswith(':' + k) for k in known if re.search(r'\b%s\b' % re.escape(k), text)) \
                    or issue.id == f'issue:{issue.source}':
                graph.add_edge(Edge(node.id, issue.id, 'based_on', f'source module {issue.source}'))


def _from_code(graph, code_result, known):
    for finding in (code_result or {}).get('findings', []):
        location = f'{finding.get("file") or "project"}:{finding.get("line") or "-"}'
        node = graph.add_node(Node(
            id=f'code:{finding["rule_id"]}:{location}', kind='code_finding', source=finding.get('source', 'rule'),
            label=f'{finding["rule_id"]} {finding.get("title", "")}', severity=finding.get('severity', 'NONE'),
            facts={'file': finding.get('file') or '', 'line': finding.get('line'),
                   'confidence': finding.get('confidence')}))
        if finding.get('file'):
            graph.add_node(Node(id=f'file:{finding["file"]}', kind='file', label=finding['file']))
            graph.add_edge(Edge(node.id, f'file:{finding["file"]}', 'located_in', location))
        quoted = {m.group(2) for m in STRING_LITERAL.finditer(finding.get('evidence') or '')}
        target = (finding.get('meta') or {}).get('target')
        for name in sorted(quoted & known):
            graph.add_edge(Edge(node.id, f'feature:{name}', 'mentions', f'{location} quotes "{name}"'))
        if target and target in known:
            graph.add_edge(Edge(node.id, f'feature:{target}', 'mentions', f'target column "{target}" at {location}'))


def build_graph(report=None, code_result=None):
    graph = EvidenceGraph()
    known = set()
    _from_report(graph, report, known)
    _from_code(graph, code_result, known)
    return graph
