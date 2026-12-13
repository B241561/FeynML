"""
Desktop-only pages to verify a fix by running the user's own script.
Registered by webapp/app.py only when engine.paths.is_desktop_mode() is true.
"""

import logging
import os
import shlex
from urllib.parse import urlparse

from flask import Blueprint, abort, render_template, request
from flask_login import login_required

from engine.paths import is_desktop_mode
from engine.proof import runner, verifier

proof_bp = Blueprint('proof', __name__, url_prefix='/proof')
_log = logging.getLogger(__name__)


@proof_bp.before_request
def _guard():
    if not is_desktop_mode():
        abort(404)
    if request.method == 'POST' and not _same_origin():
        abort(403)


def _same_origin():
    """Reject cross-site form posts (another site in the user's browser driving the local app)."""
    source = request.headers.get('Origin') or request.headers.get('Referer')
    if not source:
        return False
    return urlparse(source).netloc == request.host


def _form():
    return {
        'project_dir': (request.form.get('project_dir') or '').strip(),
        'script': (request.form.get('script') or '').strip(),
        'script_args': (request.form.get('script_args') or '').strip(),
        'metric': (request.form.get('metric') or '').strip(),
        'higher_is_better': request.form.get('higher_is_better', 'yes') == 'yes',
        'diff': (request.form.get('diff') or '').replace('\r\n', '\n'),
        'python': (request.form.get('python') or '').strip(),
        'rule_id': (request.form.get('rule_id') or '').strip()[:10],
    }


def _validate(form):
    errors = []
    if not os.path.isdir(form['project_dir']):
        errors.append('Project folder not found.')
    elif not form['script'] or not os.path.isfile(os.path.join(form['project_dir'], form['script'])):
        errors.append('Script not found inside the project folder.')
    if not form['metric']:
        errors.append('Name the metric your script writes to FEYNML_METRICS_FILE.')
    try:
        shlex.split(form['script_args'])
    except ValueError:
        errors.append('Script arguments could not be parsed.')
    if not errors:
        try:
            for old, new, _ in verifier.parse_diff(form['diff']):
                verifier._clean_path(new, form['project_dir'])
        except verifier.PatchError as exc:
            errors.append(str(exc))
    return errors


def _action(form):
    return verifier.verify_action(form['project_dir'], form['script'], form['diff'], form['metric'],
                                  shlex.split(form['script_args']))


@proof_bp.route('/verify', methods=['GET'])
@login_required
def verify_form():
    return render_template('proof/verify.html', form={'rule_id': request.args.get('rule_id', '')[:10],
                                                      'higher_is_better': True}, errors=[])


@proof_bp.route('/confirm', methods=['POST'])
@login_required
def confirm():
    form = _form()
    errors = _validate(form)
    if errors:
        return render_template('proof/verify.html', form=form, errors=errors)
    try:
        interpreter = runner.find_user_python(form['python'] or None)
    except runner.RunRefused as exc:
        return render_template('proof/verify.html', form=form, errors=[str(exc)])
    token = runner.create_confirmation(_action(form))
    command = ' '.join(shlex.quote(p) for p in [interpreter, form['script'], *shlex.split(form['script_args'])])
    return render_template('proof/confirm.html', form=form, token=token, command=command,
                           runs=verifier.RUNS_PER_SIDE, timeout=runner.DEFAULT_TIMEOUT_SECONDS)


@proof_bp.route('/run', methods=['POST'])
@login_required
def run():
    form = _form()
    if request.form.get('understand') != 'on':
        return render_template('proof/verify.html', form=form,
                               errors=['Tick the box to confirm FeynML may run your script.'])
    try:
        result = verifier.verify_fix(request.form.get('token'), form['project_dir'], form['script'], form['diff'],
                                     form['metric'], shlex.split(form['script_args']), form['higher_is_better'],
                                     rule_id=form['rule_id'] or None, python=form['python'] or None)
    except (runner.RunRefused, verifier.PatchError) as exc:
        return render_template('proof/verify.html', form=form, errors=[str(exc)])
    except Exception:
        _log.exception('Fix verification failed')
        return render_template('proof/verify.html', form=form, errors=['Verification failed unexpectedly.'])
    return render_template('proof/result.html', form=form, result=result)
