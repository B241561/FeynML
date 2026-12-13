"""/diagnostics: what is installed and working, for bug reports. Paths and logs only on desktop or for admins."""

import platform
import sys

from flask import Blueprint, render_template, session
from flask_login import login_required

from engine import health, paths
from engine.logging_setup import tail
from webapp.version import __version__

diagnostics_bp = Blueprint('diagnostics', __name__)
LOG_LINES = 150


@diagnostics_bp.route('/diagnostics')
@login_required
def diagnostics():
    desktop = paths.is_desktop_mode()
    privileged = desktop or session.get('admin_authenticated', False) is True
    engine_failures = health.check_engines(desktop=desktop)
    modules = {**health.MODULES, **(health.DESKTOP_MODULES if desktop else {})}
    engines = [(label, engine_failures.get(label)) for label in
               list(health.ENGINES.values()) + list(modules.values())]
    missing = set(health.check_optional_features())
    features = [(name, name not in missing) for name in health.OPTIONAL_FEATURES]
    info = {'FeynML version': __version__, 'Edition': 'desktop' if desktop else 'web',
            'Python': sys.version.split()[0], 'Platform': platform.platform(terse=True),
            'Frozen executable': bool(getattr(sys, 'frozen', False))}
    if privileged:
        info.update({'Data folder': paths.get_data_dir(), 'Log file': paths.get_log_file(),
                     'Reports folder': paths.get_reports_dir()})
    if desktop:
        from engine import update_check
        info['Update check'] = ('off' if update_check.opted_out(paths.get_data_dir())
                                else (update_check.latest.get('latest') or 'no newer version found'))
    logs = tail(paths.get_log_file(), LOG_LINES) if privileged else None
    text = '\n'.join([f'{k}: {v}' for k, v in info.items()] + [''] +
                     [f'{name}: {"FAILED " + err if err else "ok"}' for name, err in engines] + [''] +
                     [f'{name}: {"ok" if ok else "missing"}' for name, ok in features])
    return render_template('diagnostics.html', info=info, engines=engines, features=features, logs=logs,
                           text=text, privileged=privileged)
