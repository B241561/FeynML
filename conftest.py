from __future__ import annotations

import os
import sys


ROOT_DIR = os.path.abspath(os.path.dirname(__file__))

# Tests must never touch the real feynml.db (test_admin_auth drops all tables).
import tempfile as _tempfile
_TEST_DB_DIR = _tempfile.mkdtemp(prefix="feynml_tests_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_TEST_DB_DIR, "test.db")
os.environ.pop("FEYNML_DESKTOP_MODE", None)
# Scheduler jobs, Failure Memory and update-check state also go to the temp folder.
os.environ["FEYNML_DATA_DIR"] = os.path.join(_TEST_DB_DIR, "data")

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

for env_name in (".venv311", ".venv", "venv"):
    site_packages = os.path.join(ROOT_DIR, env_name, "Lib", "site-packages")
    if os.path.isdir(site_packages) and site_packages not in sys.path:
        sys.path.insert(0, site_packages)

try:
    import pandas as pd
except Exception:
    pd = None

if pd is not None and not hasattr(pd, "TimedOffset"):
    pd.TimedOffset = pd.Timedelta
