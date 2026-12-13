"""
Markdown summary of an evidence graph.

The template summary is always available and only restates graph facts. An
optional LLM summary is accepted only if
  * every citation [n] points to a real evidence item,
  * it cites at least one item, and
  * every number it states appears in the evidence (same value, or the same
    value as a percentage).
Otherwise the template is used and the reason is reported.
"""

import json
import re

from engine.evidence.models import SEVERITY_RANK
from engine.llm import groq_client

CITATION = re.compile(r'\[(\d{1,3})\]')
NUMBER = re.compile(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w])')
NUMBER_TOLERANCE = 0.006
MAX_ITEMS = 40

SYSTEM_PROMPT = """You summarise ML failure evidence for an engineer.
Use ONLY the numbered evidence items. Cite items like [3] after each claim.
Do not state any number that is not in the cited items. Do not claim causation:
links between items only mean they name the same feature or file.
If the evidence is thin, say so. Write 1-3 short Markdown paragraphs, no headings."""


def evidence_items(graph):
    """Numbered list of issue/code/root-cause nodes, most severe first."""
    nodes = [n for n in graph.nodes.values() if n.kind in ('issue', 'code_finding', 'root_cause')]
    nodes.sort(key=lambda n: (-SEVERITY_RANK[n.severity], n.kind != 'root_cause', n.id))
    items = []
    for number, node in enumerate(nodes[:MAX_ITEMS], 1):
        links = sorted({graph.nodes[t].label for t in graph.neighbours(node.id)
                        if graph.nodes[t].kind in ('feature', 'file')})
        items.append({'n': number, 'id': node.id, 'kind': node.kind, 'label': node.label,
                      'severity': node.severity, 'facts': node.facts, 'linked': links})
    return items


def _allowed_numbers(items):
    values = set()
    for item in items:
        blobs = [json.dumps(item['facts']), item['label']] + item['linked']
        for blob in blobs:
            for token in NUMBER.findall(blob):
                values.add(float(token))
    values |= {round(v * 100, 1) for v in list(values) if abs(v) <= 1}
    return values


def validate(text, items):
    """Return None if valid, else the reason it was rejected."""
    if not text or not text.strip():
        return 'empty answer'
    cited = [int(c) for c in CITATION.findall(text)]
    if not cited:
        return 'no citations'
    bad = sorted({c for c in cited if not 1 <= c <= len(items)})
    if bad:
        return f'cites evidence that does not exist: {bad}'
    allowed = _allowed_numbers(items)
    stripped = CITATION.sub(' ', text)
    for token in NUMBER.findall(stripped):
        value = float(token)
        if not any(abs(value - a) <= NUMBER_TOLERANCE * max(1, abs(a)) for a in allowed):
            return f'states a number not in the evidence: {token}'
    return None


def template_summary(graph, items=None):
    items = items if items is not None else evidence_items(graph)
    if not items:
        return 'No issues were found in the evidence provided. This does not prove the model is healthy.'
    by_id = {i['id']: i for i in items}
    lines = []
    for item in items[:12]:
        facts = ', '.join(f'{k} {v}' for k, v in item['facts'].items() if k not in ('file', 'line'))
        where = f' ({", ".join(item["linked"])})' if item['linked'] else ''
        lines.append(f'- **{item["severity"]}** {item["label"]}{where}{": " + facts if facts else ""} [{item["n"]}]')
    shared = []
    for node in graph.nodes.values():
        if node.kind != 'feature':
            continue
        linked = [by_id[n] for n in graph.neighbours(node.id) if n in by_id]
        kinds = {i['kind'] for i in linked}
        if 'code_finding' in kinds and 'issue' in kinds:
            refs = ' '.join(f'[{i["n"]}]' for i in sorted(linked, key=lambda i: i['n']))
            shared.append(f'- `{node.label}` is named both by a code finding and by a dataset check {refs}. '
                          'This is a shared name, not proof that one caused the other.')
    text = '\n'.join(lines)
    if shared:
        text += '\n\n**Links between code and data**\n\n' + '\n'.join(shared)
    return text


def build_summary(graph, use_llm=False, llm=None):
    items = evidence_items(graph)
    result = {'items': items, 'source': 'template', 'rejected_reason': None}
    if use_llm and items and (llm is not None or groq_client.is_configured()):
        prompt = 'Evidence items (JSON):\n' + json.dumps(items, indent=1)
        try:
            call = llm or (lambda s, u: groq_client.complete(s, u, timeout=20, max_tokens=700))
            text = call(SYSTEM_PROMPT, prompt)
            reason = validate(text, items)
        except groq_client.LLMUnavailable as exc:
            text, reason = None, f'AI unavailable ({exc.reason})'
        except Exception:
            text, reason = None, 'AI request failed'
        if reason is None:
            result.update(summary=text.strip(), source='llm')
        else:
            result['rejected_reason'] = reason
    if result['source'] == 'template':
        result['summary'] = template_summary(graph, items)
    result['markdown'] = to_markdown(result)
    return result


def to_markdown(result, title='FeynML evidence summary'):
    parts = [f'# {title}', '', result['summary'], '', '## Evidence', '']
    for item in result['items']:
        facts = '; '.join(f'{k}={v}' for k, v in item['facts'].items())
        parts.append(f'{item["n"]}. `{item["id"]}`: {item["label"]} ({item["severity"]}){" — " + facts if facts else ""}')
    parts += ['', f'_Summary source: {result["source"]}' +
              (f' (AI answer rejected: {result["rejected_reason"]})' if result.get('rejected_reason') else '') + '_']
    return '\n'.join(parts)
