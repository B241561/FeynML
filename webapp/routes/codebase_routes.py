"""Codebase Investigator pages. Uploaded code is analysed in a temp dir and never stored."""

import logging
import os
import tempfile
import time
from collections import defaultdict, deque

import json

from flask import Blueprint, Response, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from engine.codebase.pipeline import LIMITS, analyze_source, analyze_zip
from engine.llm import groq_client
from engine.proof.test_generator import SUPPORTED as TESTABLE_RULES
from engine.proof.test_generator import UnsupportedFinding, generate_test, generated_filename

codebase_bp = Blueprint('codebase', __name__, url_prefix='/codebase')
_log = logging.getLogger(__name__)

RATE_LIMIT = 10                    # investigations per user per window
RATE_WINDOW_SECONDS = 300
_recent = defaultdict(deque)


def _rate_limited(user_id):
    now = time.monotonic()
    recent = _recent[user_id]
    while recent and now - recent[0] >= RATE_WINDOW_SECONDS:
        recent.popleft()
    if len(recent) >= RATE_LIMIT:
        return True
    recent.append(now)
    return False


@codebase_bp.route('/', methods=['GET'])
@login_required
def index():
    return render_template('codebase/investigate.html', limits=LIMITS, result=None,
                           llm_available=groq_client.is_configured(), testable=TESTABLE_RULES)


@codebase_bp.route('/investigate', methods=['POST'])
@login_required
def investigate():
    if _rate_limited(current_user.id):
        flash('Too many investigations in a short time. Please wait a few minutes.', 'warning')
        return redirect(url_for('codebase.index'))
    problem = (request.form.get('problem') or '')[:20000]
    code = request.form.get('code') or ''
    use_llm = request.form.get('llm_consent') == 'on'
    upload = request.files.get('project_zip')
    try:
        if upload and upload.filename:
            if not upload.filename.lower().endswith('.zip'):
                flash('Please upload a .zip file of your project.', 'warning')
                return redirect(url_for('codebase.index'))
            handle, path = tempfile.mkstemp(suffix='.zip', prefix='feynml_upload_')
            try:
                with os.fdopen(handle, 'wb') as out:
                    upload.save(out)
                result = analyze_zip(path, problem, use_llm=use_llm)
            finally:
                os.remove(path)
            source_name = upload.filename
        elif code.strip():
            result = analyze_source(code, problem, use_llm=use_llm)
            source_name = 'pasted code'
        else:
            flash('Upload a project zip or paste some code.', 'warning')
            return redirect(url_for('codebase.index'))
    except Exception:
        _log.exception('Codebase investigation failed')
        flash('The investigation failed unexpectedly. Please try a smaller project.', 'danger')
        return redirect(url_for('codebase.index'))
    return render_template('codebase/investigate.html', limits=LIMITS, result=result,
                           source_name=source_name, problem=problem,
                           llm_available=groq_client.is_configured(), testable=TESTABLE_RULES)


@codebase_bp.route('/generate-test', methods=['POST'])
@login_required
def generate_test_file():
    """Return a pytest file for one finding. Only text is generated; nothing runs on the server."""
    try:
        meta = json.loads(request.form.get('meta') or '{}')
        line = request.form.get('line')
        finding = {'rule_id': request.form.get('rule_id', ''), 'source': 'rule',
                   'file': (request.form.get('file') or '')[:500],
                   'line': int(line) if line and line.isdigit() else None,
                   'title': (request.form.get('title') or '')[:200],
                   'explanation': (request.form.get('explanation') or '')[:2000],
                   'meta': meta if isinstance(meta, dict) else {}}
        source = generate_test(finding)
    except (UnsupportedFinding, ValueError, TypeError) as exc:
        return Response(f'Cannot generate a test for this finding: {exc}', status=400, mimetype='text/plain')
    return Response(source, mimetype='text/x-python', headers={
        'Content-Disposition': f'attachment; filename="{generated_filename(finding)}"',
        'X-Content-Type-Options': 'nosniff'})
