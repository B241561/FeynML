"""
Single source of truth for where FeynML stores user data.

Desktop mode (PyInstaller EXE, or FEYNML_DESKTOP_MODE=true) delegates to
desktop.paths, which uses a persistent per-user folder. Otherwise (local dev,
Render) data lives inside the project folder. desktop/ is only imported in
desktop mode.
"""

import os
import sys
import uuid

from werkzeug.utils import secure_filename

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_WEBAPP_DIR = os.path.join(_ROOT_DIR, 'webapp')


def is_desktop_mode():
    return (getattr(sys, 'frozen', False)
            or os.environ.get('FEYNML_DESKTOP_MODE', 'false').lower() == 'true')


def get_data_dir():
    """
    Folder for small JSON state (scheduler jobs, Failure Memory, update check).
    FEYNML_DATA_DIR overrides; desktop uses the per-user folder; otherwise ./data.
    """
    override = os.environ.get('FEYNML_DATA_DIR')
    if override:
        path = override
    elif is_desktop_mode():
        from desktop import paths
        path = str(paths.get_data_dir())
    else:
        path = os.path.join(_ROOT_DIR, 'data')
    os.makedirs(path, exist_ok=True)
    return path


def get_jobs_file():
    return os.path.join(get_data_dir(), 'monitoring_jobs.json')


def get_database_path():
    if is_desktop_mode():
        from desktop import paths
        return paths.get_database_path()
    return os.path.join(_ROOT_DIR, 'feynml.db')


def get_uploads_dir():
    """Uploaded datasets and models."""
    if is_desktop_mode():
        from desktop import paths
        return paths.get_uploads_dir()
    return os.path.join(_WEBAPP_DIR, 'uploads')


def get_reports_dir():
    """Reports from the main investigation run."""
    if is_desktop_mode():
        from desktop import paths
        return paths.get_reports_dir()
    return os.path.join(_WEBAPP_DIR, 'reports')


def get_generated_reports_dir():
    """Reports from the analysis pages. Same folder as above on desktop."""
    if is_desktop_mode():
        return get_reports_dir()
    return os.path.join(_ROOT_DIR, 'reports', 'generated')


def get_log_file():
    if is_desktop_mode():
        from desktop import paths
        return os.path.join(paths.get_logs_dir(), 'app.log')
    return os.path.join(_WEBAPP_DIR, 'logs', 'app.log')


def report_json_path(report_id):
    """
    Path of a report's JSON file, whichever writer created it. Returns the
    main reports path when the file does not exist in either folder.
    """
    main = os.path.abspath(os.path.join(get_reports_dir(), f'{report_id}.json'))
    if not os.path.exists(main):
        generated = os.path.abspath(
            os.path.join(get_generated_reports_dir(), f'{report_id}.json'))
        if os.path.exists(generated):
            return generated
    return main


def is_analysis_report(data):
    """True for the analysis-page report format written by report_builder."""
    return isinstance(data, dict) and 'results' in data and 'report_id' in data


def unique_upload_name(original_name):
    """Safe, collision-free stored name that keeps the file extension."""
    stem, ext = os.path.splitext(original_name)
    stem = secure_filename(stem)[:80] or 'upload'
    return f'{stem}_{uuid.uuid4().hex[:12]}{ext.lower()}'
