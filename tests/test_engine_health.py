"""Engine startup health check and its UI warning banner."""

import importlib

from engine import health


def test_all_engines_load_in_dev():
    assert len(health.ENGINES) == 9
    assert health.check_engines() == {}


def test_failures_are_reported_and_logged(monkeypatch, caplog):
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name.endswith("leakage_engine"):
            raise ImportError("No module named 'leakage_scanner'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(health.importlib, "import_module", fake_import)
    calibration = real_import("engine.modules.calibration_engine")
    monkeypatch.setattr(calibration, "_MODULES_LOADED", False)
    monkeypatch.setattr(calibration, "_IMPORT_ERROR", "boom", raising=False)

    failures = health.check_engines()

    assert set(failures) == {"Calibration", "Leakage"}
    assert failures["Calibration"] == "boom"
    assert "leakage_scanner" in failures["Leakage"]
    assert "ENGINE_LOAD_FAILED engine=Leakage" in caplog.text


def test_banner_names_failed_engines(monkeypatch):
    from webapp import app as flask_app
    import sys

    app_module = sys.modules["webapp.app"]
    client = flask_app.test_client()
    assert "engine-health-warning" not in client.get("/about").get_data(as_text=True)

    monkeypatch.setattr(app_module, "ENGINE_FAILURES", {"Leakage": "x", "Calibration": "y"})
    page = client.get("/about").get_data(as_text=True)
    assert "engine-health-warning" in page
    assert "Leakage, Calibration" in page


def test_optional_features_are_reported_and_logged(monkeypatch, caplog):
    def fake_import(name, *args, **kwargs):
        if name in ("dowhy", "cleanlab.filter"):
            raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr(health.importlib, "import_module", fake_import)

    missing = health.check_optional_features()

    assert missing == ["Confident-learning label noise (cleanlab)",
                       "DoWhy causal analysis (dowhy)"]
    assert "OPTIONAL_FEATURE_MISSING feature=DoWhy causal analysis" in caplog.text


def test_optional_features_show_a_note_but_no_banner(monkeypatch):
    import sys
    from webapp import app as flask_app

    app_module = sys.modules["webapp.app"]
    monkeypatch.setattr(app_module, "ENGINE_FAILURES", {})
    monkeypatch.setattr(app_module, "MISSING_OPTIONAL_FEATURES", [])
    client = flask_app.test_client()
    assert "optional-features-note" not in client.get("/about").get_data(as_text=True)

    monkeypatch.setattr(app_module, "MISSING_OPTIONAL_FEATURES", ["DoWhy causal analysis (dowhy)"])
    page = client.get("/about").get_data(as_text=True)
    assert "optional-features-note" in page
    assert "DoWhy causal analysis (dowhy)" in page
    assert "engine-health-warning" not in page
