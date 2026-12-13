"""
Tiny stdlib scheduler for batch-monitoring jobs, stored in a JSON file.

    jobs.json: [{"id", "owner_id", "model_id", "reference_dataset_id",
                 "current_dataset_id", "target", "pred", "interval", "next_run",
                 "last_run", "last_status", "enabled"}]

Desktop: a background thread calls run_pending() every minute.
Web: nothing runs in the background; an external cron calls the trigger
endpoint, which calls run_pending() once (see webapp/routes/ops_routes.py).
The clock is injectable so tests never sleep.
"""

import json
import os
import tempfile
import threading
import time
import uuid

INTERVALS = {'hourly': 3600, 'daily': 86400, 'weekly': 7 * 86400}
MAX_JOBS_PER_USER = 20
MAX_JOBS_PER_TICK = 10
_file_lock = threading.Lock()


def load_jobs(path):
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_jobs(path, jobs):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or '.', prefix='.jobs_')
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump(jobs, handle, indent=1)
    os.replace(tmp, path)          # atomic: a crash never leaves half a file


def add_job(path, owner_id, model_id, reference_dataset_id, current_dataset_id, interval,
            target=None, pred=None, now=None):
    if interval not in INTERVALS:
        raise ValueError(f'interval must be one of {", ".join(INTERVALS)}')
    now = time.time() if now is None else now
    with _file_lock:
        jobs = load_jobs(path)
        if sum(1 for j in jobs if j.get('owner_id') == owner_id) >= MAX_JOBS_PER_USER:
            raise ValueError(f'At most {MAX_JOBS_PER_USER} scheduled jobs per user.')
        job = {'id': uuid.uuid4().hex[:12], 'owner_id': owner_id, 'model_id': model_id,
               'reference_dataset_id': reference_dataset_id, 'current_dataset_id': current_dataset_id,
               'target': target or None, 'pred': pred or None, 'interval': interval,
               'next_run': now + INTERVALS[interval], 'last_run': None, 'last_status': None, 'enabled': True}
        jobs.append(job)
        save_jobs(path, jobs)
    return job


def remove_job(path, owner_id, job_id):
    with _file_lock:
        jobs = load_jobs(path)
        kept = [j for j in jobs if not (j.get('id') == job_id and j.get('owner_id') == owner_id)]
        save_jobs(path, kept)
    return len(kept) != len(jobs)


def jobs_for(path, owner_id):
    return [j for j in load_jobs(path) if j.get('owner_id') == owner_id]


def due_jobs(jobs, now):
    return sorted((j for j in jobs if j.get('enabled') and (j.get('next_run') or 0) <= now),
                  key=lambda j: j['next_run'])


def run_pending(path, execute, clock=time.time):
    """Run every due job once. `execute(job)` returns a short status string."""
    now = clock()
    with _file_lock:
        jobs = load_jobs(path)
        due = due_jobs(jobs, now)[:MAX_JOBS_PER_TICK]
        for job in due:          # reserve first, so an overlapping tick cannot run it twice
            job['next_run'] = now + INTERVALS.get(job['interval'], 86400)
        save_jobs(path, jobs)
    results = []
    for job in due:
        try:
            status = execute(job) or 'ok'
        except Exception as exc:          # one broken job must not stop the others
            status = f'error: {type(exc).__name__}'
        results.append((job['id'], status))
    with _file_lock:
        jobs = load_jobs(path)
        for job in jobs:
            for job_id, status in results:
                if job['id'] == job_id:
                    job['last_run'], job['last_status'] = now, status[:200]
        save_jobs(path, jobs)
    return results


class BackgroundScheduler:
    """Desktop only: ticks run_pending on a daemon thread."""

    def __init__(self, path, execute, tick_seconds=60, clock=time.time):
        self.path, self.execute, self.tick, self.clock = path, execute, tick_seconds, clock
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name='feynml-scheduler', daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(self.tick):
            try:
                run_pending(self.path, self.execute, self.clock)
            except Exception:
                pass
