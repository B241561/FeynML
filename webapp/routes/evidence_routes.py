"""Evidence graph page: one of the user's saved reports, optionally plus their code."""

import json
import logging
import os
import tempfile

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from engine import memory, paths
from engine.evidence.builder import build_graph
from engine.evidence.report import build_summary
from engine.llm import groq_client
from webapp.models import Analysis, Report

evidence_bp = Blueprint('evidence', __name__, url_prefix='/evidence')
_log = logging.getLogger(__name__)
KIND_COLORS = {'issue': '#ef4444', 'feature': '#6366f1', 'code_finding': '#f59e0b',
               'file': '#94a3b8', 'root_cause': '#10b981'}


def _owned_report_ids():
    ids = {r.report_id for r in Report.query.filter_by(user_id=current_user.id).all()}
    ids |= {a.report_id for a in Analysis.query.filter_by(user_id=current_user.id).all() if a.report_id}
    return ids


def _load_owned_report(report_id):
    if not report_id or report_id not in _owned_report_ids():
        return None
    path = paths.report_json_path(report_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def layout(graph):
    """Deterministic positions; networkx if present, else a circle."""
    ids = list(graph.nodes)
    if not ids:
        return {}
    try:
        import networkx as nx
        g = nx.Graph()
        g.add_nodes_from(ids)
        g.add_edges_from((e.source, e.target) for e in graph.edges)
        pos = nx.spring_layout(g, seed=7)
        return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}
    except Exception:
        import math
        return {k: (math.cos(2 * math.pi * i / len(ids)), math.sin(2 * math.pi * i / len(ids)))
                for i, k in enumerate(ids)}


def plot_data(graph):
    pos = layout(graph)
    nodes = [{'id': n.id, 'label': n.label[:60], 'kind': n.kind, 'severity': n.severity,
              'x': pos[n.id][0], 'y': pos[n.id][1], 'color': KIND_COLORS[n.kind]} for n in graph.nodes.values()]
    edges = [{'x': [pos[e.source][0], pos[e.target][0]], 'y': [pos[e.source][1], pos[e.target][1]],
              'relation': e.relation} for e in graph.edges]
    return {'nodes': nodes, 'edges': edges}


@evidence_bp.route('/', methods=['GET'])
@login_required
def index():
    reports = (Analysis.query.filter_by(user_id=current_user.id)
               .filter(Analysis.report_id.isnot(None)).order_by(Analysis.created_at.desc()).limit(50).all())
    return render_template('evidence/graph.html', reports=reports, result=None,
                           llm_available=groq_client.is_configured())


@evidence_bp.route('/build', methods=['POST'])
@login_required
def build():
    report_id = request.form.get('report_id') or ''
    report = _load_owned_report(report_id) if report_id else None
    if report_id and report is None:
        flash('That report was not found.', 'warning')
        return redirect(url_for('evidence.index'))
    code_result = None
    upload = request.files.get('project_zip')
    try:
        if upload and upload.filename and upload.filename.lower().endswith('.zip'):
            from engine.codebase.pipeline import analyze_zip
            handle, path = tempfile.mkstemp(suffix='.zip', prefix='feynml_upload_')
            try:
                with os.fdopen(handle, 'wb') as out:
                    upload.save(out)
                code_result = analyze_zip(path)          # rules only; source is never stored
            finally:
                os.remove(path)
        if report is None and code_result is None:
            flash('Choose a report or upload code.', 'warning')
            return redirect(url_for('evidence.index'))
        graph = build_graph(report, code_result)
        summary = build_summary(graph, use_llm=request.form.get('llm_consent') == 'on')
        signals = memory.signals_from_graph(graph)
        matches = memory.match(paths.get_data_dir(), current_user.id, signals)
    except Exception:
        _log.exception('Evidence graph failed')
        flash('The evidence graph could not be built.', 'danger')
        return redirect(url_for('evidence.index'))
    return render_template('evidence/graph.html', reports=None, result={
        'graph': graph.to_dict(), 'plot': plot_data(graph), 'summary': summary,
        'code_errors': (code_result or {}).get('errors', []), 'signals': signals, 'matches': matches},
        llm_available=groq_client.is_configured())


@evidence_bp.route('/memory', methods=['GET'])
@login_required
def memory_page():
    entries = sorted(memory.list_entries(paths.get_data_dir(), current_user.id), key=lambda e: -e['created_at'])
    return render_template('evidence/memory.html', entries=entries)


@evidence_bp.route('/memory/remember', methods=['POST'])
@login_required
def memory_remember():
    try:
        signals = json.loads(request.form.get('signals') or '[]')
        memory.remember(paths.get_data_dir(), current_user.id, request.form.get('title'), signals,
                        request.form.get('resolution'))
        flash('Saved to Failure Memory. Confirm it once the fix is known to work, so it is used for matching.', 'success')
    except (ValueError, TypeError) as exc:
        flash(str(exc) if isinstance(exc, ValueError) else 'Could not save that case.', 'warning')
    return redirect(url_for('evidence.memory_page'))


@evidence_bp.route('/memory/<entry_id>/confirm', methods=['POST'])
@login_required
def memory_confirm(entry_id):
    if not memory.confirm(paths.get_data_dir(), current_user.id, entry_id, request.form.get('resolution')):
        flash('Entry not found.', 'warning')
    return redirect(url_for('evidence.memory_page'))


@evidence_bp.route('/memory/<entry_id>/delete', methods=['POST'])
@login_required
def memory_delete(entry_id):
    memory.delete(paths.get_data_dir(), current_user.id, entry_id)
    return redirect(url_for('evidence.memory_page'))
