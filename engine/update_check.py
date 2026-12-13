"""
Desktop-only check for a newer FeynML release.

* One fixed URL (GitHub releases API of this project); nothing about the user
  or their data is sent, only a generic User-Agent.
* Silent on any failure (offline, proxy, rate limit, bad JSON).
* At most once per CHECK_INTERVAL_SECONDS; result cached in the data folder.
* Opt out with FEYNML_NO_UPDATE_CHECK=true or by creating
  <data dir>/no_update_check.
"""

import json
import os
import re
import threading
import time
import urllib.request

RELEASES_API = 'https://api.github.com/repos/B241561/FeynML/releases/latest'
RELEASE_PAGE_PREFIX = 'https://github.com/B241561/FeynML/releases/'
TIMEOUT_SECONDS = 4
CHECK_INTERVAL_SECONDS = 24 * 3600
STATE_FILE = 'update_check.json'
OPT_OUT_FILE = 'no_update_check'
_VERSION = re.compile(r'^v?(\d+)\.(\d+)\.(\d+)$')

latest = {'available': False}       # read by the web layer


def parse_version(text):
    match = _VERSION.match(str(text or '').strip())
    return tuple(int(x) for x in match.groups()) if match else None


def opted_out(data_dir):
    return (os.environ.get('FEYNML_NO_UPDATE_CHECK', '').lower() == 'true'
            or os.path.exists(os.path.join(data_dir, OPT_OUT_FILE)))


def _fetch(current_version):
    request = urllib.request.Request(RELEASES_API, headers={
        'User-Agent': f'FeynML-update-check/{current_version}', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.loads(response.read(200_000).decode('utf-8'))


def check(current_version, data_dir, desktop, now=None, fetch=_fetch):
    """Return {'available', 'latest', 'url'} or None when skipped/failed. Never raises."""
    try:
        if not desktop or opted_out(data_dir):
            return None
        now = time.time() if now is None else now
        state_path = os.path.join(data_dir, STATE_FILE)
        try:
            with open(state_path, encoding='utf-8') as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            state = {}
        if 'checked_at' in state and now - float(state['checked_at']) < CHECK_INTERVAL_SECONDS:
            release = state.get('release') or {}
        else:
            data = fetch(current_version)
            release = {'tag': str(data.get('tag_name', ''))[:40], 'url': str(data.get('html_url', ''))[:300],
                       'draft': bool(data.get('draft')), 'prerelease': bool(data.get('prerelease'))}
            os.makedirs(data_dir, exist_ok=True)
            with open(state_path, 'w', encoding='utf-8') as handle:
                json.dump({'checked_at': now, 'release': release}, handle)
        newest, mine = parse_version(release.get('tag')), parse_version(current_version)
        url = release.get('url', '')
        if (not newest or not mine or release.get('draft') or release.get('prerelease')
                or not url.startswith(RELEASE_PAGE_PREFIX)):
            return {'available': False}
        return {'available': newest > mine, 'latest': '.'.join(map(str, newest)), 'url': url}
    except Exception:
        return None


def check_in_background(current_version, data_dir, desktop):
    def run():
        result = check(current_version, data_dir, desktop)
        if result:
            latest.update(result)
    if desktop:
        threading.Thread(target=run, name='feynml-update-check', daemon=True).start()
