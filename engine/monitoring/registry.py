"""
Lifecycle stage of a model version, kept in the existing JSON column
ModelVersion.deployment_metadata (no schema change):

    deployment_metadata = {"stage": "production",
                           "stage_history": [{"stage": ..., "at": iso, "by": "user:1"}], ...}
"""

from datetime import datetime, timezone

STAGES = ('development', 'staging', 'production', 'archived')
DEFAULT_STAGE = 'development'
MAX_HISTORY = 50


def get_stage(version):
    meta = version.deployment_metadata or {}
    stage = meta.get('stage') if isinstance(meta, dict) else None
    return stage if stage in STAGES else DEFAULT_STAGE


def _with_stage(meta, stage, actor, now):
    meta = dict(meta or {})          # new object, so SQLAlchemy sees the JSON change
    history = list(meta.get('stage_history', []))[-(MAX_HISTORY - 1):]
    history.append({'stage': stage, 'at': now.isoformat(), 'by': actor})
    meta.update(stage=stage, stage_history=history)
    return meta


def set_stage(version, stage, siblings=(), actor='', now=None):
    """
    Change a version's stage. Only one version of a model may be in production:
    promoting one moves any other production sibling to staging. Returns the
    versions that changed.
    """
    if stage not in STAGES:
        raise ValueError(f'stage must be one of {", ".join(STAGES)}')
    now = now or datetime.now(timezone.utc)
    changed = []
    if stage == 'production':
        for other in siblings:
            if other is not version and get_stage(other) == 'production':
                other.deployment_metadata = _with_stage(other.deployment_metadata, 'staging', actor, now)
                changed.append(other)
    if get_stage(version) != stage:
        version.deployment_metadata = _with_stage(version.deployment_metadata, stage, actor, now)
        changed.append(version)
    return changed


def clean_metadata(raw):
    """User-supplied model metadata: a flat dict of short strings/numbers."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in list(raw.items())[:30]:
        if isinstance(value, (str, int, float, bool)) and len(str(key)) <= 60:
            out[str(key)] = value if not isinstance(value, str) else value[:500]
    return out
