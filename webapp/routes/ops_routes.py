"""Model registry page, prediction comparison, batch monitoring, schedules and the cron trigger."""

import hmac
import logging
import os
import time
from collections import deque

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from engine import paths
from engine.monitoring import registry, scheduler
from engine.monitoring.compare import compare_predictions
from webapp.extensions import db
from webapp.models import Alert, Dataset, ModelVersion, MonitoredModel, MonitoringRun
from webapp.services import batch_service

ops_bp = Blueprint('ops', __name__, url_prefix='/models')
_log = logging.getLogger(__name__)

CRON_RATE_LIMIT = 12               # trigger calls per hour, whole server
_cron_calls = deque()


def _models():
    return (MonitoredModel.query.filter_by(owner=batch_service.owner_key(current_user.id))
            .order_by(MonitoredModel.created_at.desc()).all())


def _datasets():
    return Dataset.query.filter_by(user_id=current_user.id).order_by(Dataset.uploaded_at.desc()).all()


def _model_or_404(model_id):
    model = batch_service.owned_model(current_user.id, model_id)
    if model is None:
        abort(404)
    return model


@ops_bp.route('/', methods=['GET'])
@login_required
def registry_page():
    models = _models()
    rows = []
    for model in models:
        versions = ModelVersion.query.filter_by(model_id=model.id).order_by(ModelVersion.created_at.desc()).all()
        runs = (MonitoringRun.query.filter_by(model_id=model.id)
                .order_by(MonitoringRun.created_at.desc()).limit(5).all())
        open_alerts = Alert.query.filter_by(model_id=model.id, status='OPEN').count()
        rows.append({'model': model, 'versions': [(v, registry.get_stage(v)) for v in versions],
                     'runs': runs, 'open_alerts': open_alerts})
    return render_template('ops/registry.html', rows=rows, stages=registry.STAGES, datasets=_datasets(),
                           jobs=scheduler.jobs_for(paths.get_jobs_file(), current_user.id),
                           intervals=list(scheduler.INTERVALS), cron_enabled=bool(os.environ.get('FEYNML_CRON_TOKEN')))


@ops_bp.route('/register', methods=['POST'])
@login_required
def register_model():
    model_id = (request.form.get('model_id') or '').strip()[:100]
    name = (request.form.get('model_name') or '').strip()[:200]
    task = request.form.get('task_type') if request.form.get('task_type') in ('classification', 'regression') else None
    if not model_id or not name or not task:
        flash('Model id, name and task type are required.', 'warning')
    elif MonitoredModel.query.filter_by(model_id=model_id).first():
        flash('That model id is already taken.', 'warning')
    else:
        meta = registry.clean_metadata({'framework': request.form.get('framework', ''),
                                        'owner_team': request.form.get('owner_team', '')})
        db.session.add(MonitoredModel(model_id=model_id, model_name=name, task_type=task,
                                      description=(request.form.get('description') or '')[:2000],
                                      owner=batch_service.owner_key(current_user.id), model_metadata=meta))
        db.session.commit()
        flash(f'Registered {name}.', 'success')
    return redirect(url_for('ops.registry_page'))


@ops_bp.route('/<model_id>/versions', methods=['POST'])
@login_required
def add_version(model_id):
    model = _model_or_404(model_id)
    name = (request.form.get('version_name') or '').strip()[:50]
    if not name or ModelVersion.query.filter_by(model_id=model.id, version_name=name).first():
        flash('Give the version a new, unique name.', 'warning')
        return redirect(url_for('ops.registry_page'))
    version = ModelVersion(model_id=model.id, version_id=f'{model.model_id}:{name}', version_name=name,
                           task_type=model.task_type, deployment_metadata={'stage': 'development'},
                           evaluation_metadata=registry.clean_metadata({'notes': request.form.get('notes', '')}))
    db.session.add(version)
    db.session.commit()
    return redirect(url_for('ops.registry_page'))


@ops_bp.route('/<model_id>/versions/<version_name>/stage', methods=['POST'])
@login_required
def set_stage(model_id, version_name):
    model = _model_or_404(model_id)
    versions = ModelVersion.query.filter_by(model_id=model.id).all()
    version = next((v for v in versions if v.version_name == version_name), None)
    if version is None:
        abort(404)
    try:
        changed = registry.set_stage(version, request.form.get('stage'), versions,
                                     actor=batch_service.owner_key(current_user.id))
    except ValueError as exc:
        flash(str(exc), 'warning')
        return redirect(url_for('ops.registry_page'))
    db.session.commit()
    if len(changed) > 1:
        flash('The previous production version was moved to staging.', 'info')
    return redirect(url_for('ops.registry_page'))


@ops_bp.route('/compare', methods=['GET', 'POST'])
@login_required
def compare():
    datasets, result, form = _datasets(), None, request.form
    if request.method == 'POST':
        dataset = batch_service.owned_dataset(current_user.id, form.get('dataset_id'))
        if dataset is None:
            flash('Choose one of your datasets.', 'warning')
        else:
            try:
                segments = [c.strip() for c in (form.get('segments') or '').split(',') if c.strip()][:3]
                result = compare_predictions(batch_service.read_dataset(dataset), form.get('target', '').strip(),
                                             form.get('pred_a', '').strip(), form.get('pred_b', '').strip(),
                                             segments, form.get('task', 'classification'))
            except ValueError as exc:
                flash(str(exc), 'warning')
            except Exception:
                _log.exception('Comparison failed')
                flash('The comparison failed. Check the column names and types.', 'danger')
    return render_template('ops/compare.html', datasets=datasets, result=result, form=form)


@ops_bp.route('/<model_id>/batch', methods=['POST'])
@login_required
def batch(model_id):
    model = _model_or_404(model_id)
    try:
        run, result = batch_service.run_and_store(current_user.id, model.model_id, request.form.get('reference_id'),
                                                  request.form.get('current_id'), request.form.get('target'),
                                                  request.form.get('pred'))
    except PermissionError:
        abort(404)
    except ValueError as exc:
        flash(str(exc), 'warning')
        return redirect(url_for('ops.registry_page'))
    except Exception:
        _log.exception('Batch monitoring failed')
        flash('The monitoring run failed. Check that both datasets have the same columns.', 'danger')
        return redirect(url_for('ops.registry_page'))
    return render_template('ops/batch.html', model=model, run=run, result=result)


@ops_bp.route('/<model_id>/schedule', methods=['POST'])
@login_required
def schedule(model_id):
    model = _model_or_404(model_id)
    ref = batch_service.owned_dataset(current_user.id, request.form.get('reference_id'))
    cur = batch_service.owned_dataset(current_user.id, request.form.get('current_id'))
    if ref is None or cur is None:
        abort(404)
    try:
        scheduler.add_job(paths.get_jobs_file(), current_user.id, model.model_id, ref.id, cur.id,
                          request.form.get('interval'), request.form.get('target'), request.form.get('pred'))
        flash('Scheduled.', 'success')
    except ValueError as exc:
        flash(str(exc), 'warning')
    return redirect(url_for('ops.registry_page'))


@ops_bp.route('/jobs/<job_id>/delete', methods=['POST'])
@login_required
def delete_job(job_id):
    scheduler.remove_job(paths.get_jobs_file(), current_user.id, job_id)
    return redirect(url_for('ops.registry_page'))


def _cron_rate_limited(now=None):
    now = time.monotonic() if now is None else now
    while _cron_calls and now - _cron_calls[0] >= 3600:
        _cron_calls.popleft()
    if len(_cron_calls) >= CRON_RATE_LIMIT:
        return True
    _cron_calls.append(now)
    return False


@ops_bp.route('/cron/run-due', methods=['POST'])
def cron_run_due():
    """For an external scheduler on the web edition. Disabled unless FEYNML_CRON_TOKEN is set."""
    expected = os.environ.get('FEYNML_CRON_TOKEN', '')
    if len(expected) < 16:
        abort(404)
    supplied = request.headers.get('X-FeynML-Cron-Token', '')
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        return jsonify({'error': 'forbidden'}), 403
    if _cron_rate_limited():
        return jsonify({'error': 'rate limited'}), 429
    from flask import current_app
    results = scheduler.run_pending(paths.get_jobs_file(),
                                    batch_service.scheduled_job_runner(current_app._get_current_object()))
    return jsonify({'ran': len(results), 'results': [{'job': j, 'status': s} for j, s in results]})
