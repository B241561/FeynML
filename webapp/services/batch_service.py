"""Database side of batch monitoring: load owned datasets, run, store MonitoringRun + Alerts."""

import hashlib
import uuid
from datetime import datetime

import pandas as pd

from engine.monitoring.batch import run_batch
from webapp.extensions import db
from webapp.models import Alert, Dataset, ModelVersion, MonitoredModel, MonitoringRun

MAX_ROWS = 200_000


def owner_key(user_id):
    return f'user:{user_id}'


def owned_model(user_id, model_id):
    return MonitoredModel.query.filter_by(model_id=model_id, owner=owner_key(user_id)).first()


def owned_dataset(user_id, dataset_id):
    try:
        dataset_id = int(dataset_id)
    except (TypeError, ValueError):
        return None
    return Dataset.query.filter_by(id=dataset_id, user_id=user_id).first()


def read_dataset(dataset):
    path = dataset.upload_path
    if path.lower().endswith('.csv'):
        return pd.read_csv(path, nrows=MAX_ROWS)
    return pd.read_json(path, lines=True, nrows=MAX_ROWS)


def run_and_store(user_id, model_id, reference_id, current_id, target=None, pred=None, trigger='MANUAL'):
    """Every object is checked against user_id before anything is read."""
    model = owned_model(user_id, model_id)
    reference = owned_dataset(user_id, reference_id)
    current = owned_dataset(user_id, current_id)
    if model is None or reference is None or current is None:
        raise PermissionError('Model or dataset not found.')
    result = run_batch(read_dataset(reference), read_dataset(current), target=target or None, pred=pred or None)
    version = (ModelVersion.query.filter_by(model_id=model.id)
               .order_by(ModelVersion.created_at.desc()).first())
    now = datetime.utcnow()
    run = MonitoringRun(run_id=uuid.uuid4().hex, model_id=model.id, version_id=version.id if version else None,
                        trigger_type=trigger, status='SUCCESS', started_at=now, completed_at=now,
                        reference_info={'dataset_id': reference.id, 'name': reference.original_name,
                                        'rows': result['rows']['reference']},
                        current_info={'dataset_id': current.id, 'name': current.original_name,
                                      'rows': result['rows']['current']},
                        results={'batch': result}, health_status=result['health_status'])
    db.session.add(run)
    db.session.flush()
    for alert in result['alerts']:
        key = hashlib.sha1(f'{model.id}:{alert["metric"]}'.encode()).hexdigest()
        db.session.add(Alert(alert_id=uuid.uuid4().hex, model_id=model.id, run_id=run.id,
                             version_id=run.version_id, alert_type=alert['alert_type'],
                             severity=alert['severity'], metric=alert['metric'][:100],
                             observed_value=alert['observed_value'], threshold=alert['threshold'],
                             message=alert['message'], deduplication_key=key))
    db.session.commit()
    return run, result


def scheduled_job_runner(app):
    """execute(job) callable for engine.monitoring.scheduler.run_pending."""
    def execute(job):
        with app.app_context():
            run, result = run_and_store(job['owner_id'], job['model_id'], job['reference_dataset_id'],
                                        job['current_dataset_id'], job.get('target'), job.get('pred'),
                                        trigger='SCHEDULED')
            return f'{result["health_status"]}, {len(result["alerts"])} alert(s)'
    return execute
