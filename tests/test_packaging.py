"""Every module the health check expects is importable and bundled by the PyInstaller spec."""

import importlib
import os
import re

from engine import health

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = open(os.path.join(ROOT, "FeynML.spec"), encoding="utf-8").read()
HIDDEN = set(re.findall(r"'([\w.]+)'", SPEC.split("hiddenimports=[", 1)[1].split("]", 1)[0]))


def test_health_modules_are_in_spec_and_import():
    for module in {**health.MODULES, **health.DESKTOP_MODULES}:
        assert module in HIDDEN, f"{module} missing from FeynML.spec hiddenimports"
        importlib.import_module(module)


def test_new_routes_and_services_are_in_spec():
    for module in ("webapp.routes.codebase_routes", "webapp.routes.proof_routes", "webapp.routes.evidence_routes",
                   "webapp.routes.ops_routes", "webapp.routes.diagnostics_routes", "webapp.services.batch_service",
                   "statsmodels.stats.outliers_influence"):
        assert module in HIDDEN, module


def test_desktop_modules_are_not_checked_on_web(monkeypatch):
    imported = []
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *a: imported.append(name) or real(name, *a))
    health.check_engines(desktop=False)
    assert not set(imported) & set(health.DESKTOP_MODULES)
