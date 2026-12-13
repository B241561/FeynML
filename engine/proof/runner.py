"""
Run the user's own scripts or generated tests: DESKTOP EDITION ONLY.

Safety model (this is the user's code on the user's machine, run because they
asked, but we still limit the blast radius):
  * Every run needs a single-use confirmation token bound to the exact action
    (project folder, command, diff) the user saw and approved. Tokens expire.
  * The project is copied to a temp folder first; symlinks are not copied, so
    the run cannot write through them into the original project.
  * Only an allowlist of environment variables is passed (no API keys).
  * Wall-clock timeout; on timeout the whole process tree is killed.
  * stdout/stderr are capped.
  * The user's own Python is used, never the frozen FeynML executable.

The web app never imports this module (see tests/test_proof_runner.py).
"""

import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from engine.paths import is_desktop_mode

TOKEN_TTL_SECONDS = 600
DEFAULT_TIMEOUT_SECONDS = 300
MAX_OUTPUT_BYTES = 64 * 1024
MAX_COPY_BYTES = 500 * 1024 * 1024
COPY_SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.venv', 'venv', '.mypy_cache', '.pytest_cache'}
ENV_ALLOWLIST = ('PATH', 'SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP',
                 'TMPDIR', 'HOME', 'USERPROFILE', 'LANG', 'LC_ALL', 'LOCALAPPDATA', 'APPDATA')

_tokens = {}
_lock = threading.Lock()


class RunRefused(Exception):
    pass


def action_fingerprint(action):
    return hashlib.sha256(json.dumps(action, sort_keys=True).encode()).hexdigest()


def _require_desktop():
    if not is_desktop_mode():
        raise RunRefused('Running code is only available in the FeynML desktop edition.')


def create_confirmation(action, now=None):
    """Return a token the UI must send back, unchanged, to run exactly this action."""
    _require_desktop()
    now = time.time() if now is None else now
    token = secrets.token_urlsafe(32)
    with _lock:
        for old in [t for t, (_, exp) in _tokens.items() if exp < now]:
            del _tokens[old]
        _tokens[token] = (action_fingerprint(action), now + TOKEN_TTL_SECONDS)
    return token


def consume_confirmation(token, action, now=None):
    """Single use: the token is removed whether or not it matches."""
    _require_desktop()
    now = time.time() if now is None else now
    with _lock:
        entry = _tokens.pop(token or '', None)
    if entry is None:
        raise RunRefused('This confirmation was already used or never issued. Please confirm again.')
    fingerprint, expires = entry
    if expires < now:
        raise RunRefused('The confirmation expired. Please confirm again.')
    if not secrets.compare_digest(fingerprint, action_fingerprint(action)):
        raise RunRefused('The action changed after it was confirmed. Please confirm again.')


def find_user_python(preferred=None):
    """The user's interpreter: an explicit path, else python on PATH; never the frozen EXE."""
    candidates = [preferred] if preferred else []
    if not getattr(sys, 'frozen', False):
        candidates.append(sys.executable)
    candidates += [shutil.which('python3'), shutil.which('python'), shutil.which('py')]
    frozen_exe = os.path.realpath(sys.executable) if getattr(sys, 'frozen', False) else None
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.path.realpath(candidate) != frozen_exe:
            return candidate
    raise RunRefused('No Python interpreter was found. Install Python or set its path in the form.')


def copy_project(src, dest_parent):
    """Copy regular files only (no symlinks, no junk dirs) into dest_parent/project."""
    src = os.path.realpath(src)
    if not os.path.isdir(src):
        raise RunRefused('The project folder does not exist.')
    dest = os.path.join(dest_parent, 'project')
    total = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in COPY_SKIP_DIRS
                       and not os.path.islink(os.path.join(dirpath, d))]
        rel = os.path.relpath(dirpath, src)
        os.makedirs(os.path.join(dest, rel), exist_ok=True)
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            total += os.path.getsize(path)
            if total > MAX_COPY_BYTES:
                raise RunRefused('The project folder is too large to copy (over 500 MB).')
            shutil.copy2(path, os.path.join(dest, rel, name), follow_symlinks=False)
    return dest


def safe_env(extra=None):
    env = {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
    env.update({'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1', 'MPLBACKEND': 'Agg'})
    env.update(extra or {})
    return env


def _kill_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def _read_capped(stream, sink):
    size = 0
    for chunk in iter(lambda: stream.read(4096), b''):
        if size < MAX_OUTPUT_BYTES:
            sink.append(chunk[:MAX_OUTPUT_BYTES - size])
        size += len(chunk)
    sink.append(b'' if size <= MAX_OUTPUT_BYTES else f'\n[output truncated: {size} bytes]'.encode())


def execute(argv, cwd, env, timeout=DEFAULT_TIMEOUT_SECONDS):
    """Run argv (a list, never a shell string). Call only after consume_confirmation."""
    _require_desktop()
    kwargs = {'cwd': cwd, 'env': env, 'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE,
              'stdin': subprocess.DEVNULL}
    if os.name == 'nt':
        kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    else:
        kwargs['start_new_session'] = True
    started = time.monotonic()
    proc = subprocess.Popen(list(argv), **kwargs)
    out, err = [], []
    readers = [threading.Thread(target=_read_capped, args=(proc.stdout, out), daemon=True),
               threading.Thread(target=_read_capped, args=(proc.stderr, err), daemon=True)]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        proc.wait()
    for reader in readers:
        reader.join(5)
    return {'returncode': proc.returncode, 'timed_out': timed_out,
            'seconds': round(time.monotonic() - started, 2),
            'stdout': b''.join(out).decode('utf-8', errors='replace'),
            'stderr': b''.join(err).decode('utf-8', errors='replace')}


def run_generated_test(token, project_dir, test_source, test_name, python=None,
                       timeout=DEFAULT_TIMEOUT_SECONDS):
    """Run one generated test file against a temp copy of the project."""
    action = {'kind': 'test', 'project': os.path.realpath(project_dir), 'test': test_source}
    consume_confirmation(token, action)
    interpreter = find_user_python(python)
    with tempfile.TemporaryDirectory(prefix='feynml_run_') as tmp:
        project = copy_project(project_dir, tmp)
        test_path = os.path.join(tmp, os.path.basename(test_name))
        with open(test_path, 'w', encoding='utf-8') as handle:
            handle.write(test_source)
        result = execute([interpreter, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', test_path],
                         cwd=tmp, env=safe_env({'FEYNML_PROJECT_ROOT': project}), timeout=timeout)
    result['passed'] = result['returncode'] == 0 and not result['timed_out']
    return result
