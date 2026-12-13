"""Stage 6: registry stages, comparison, batch monitoring, isolation, scheduler, cron, memory."""

import os
import sqlite3
import uuid

import numpy as np
import pandas as pd
import pytest

from engine import memory, paths
from engine.monitoring import registry, scheduler
from engine.monitoring.batch import psi, run_batch
from engine.monitoring.compare import compare_predictions
from webapp import app as flask_app
from webapp.extensions import db
from webapp.models import Alert, Dataset, ModelVersion, MonitoredModel, MonitoringRun, User
from webapp.routes import ops_routes


# --- pure engine --------------------------------------------------------------

class V:
    def __init__(self, stage=None):
        self.deployment_metadata = {"stage": stage} if stage else None


def test_stage_rules():
    a, b = V("production"), V()
    assert registry.get_stage(b) == "development"
    changed = registry.set_stage(b, "production", [a, b], actor="user:1")
    assert registry.get_stage(b) == "production" and registry.get_stage(a) == "staging"
    assert len(changed) == 2 and b.deployment_metadata["stage_history"][-1]["by"] == "user:1"
    with pytest.raises(ValueError):
        registry.set_stage(b, "live", [b])
    assert registry.clean_metadata({"a": "x" * 900, "b": {"nested": 1}, "c": 3}) == {"a": "x" * 500, "c": 3}


def test_compare_finds_real_difference_and_refuses_noise():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good = np.where(rng.random(600) < 0.9, y, 1 - y)
    bad = np.where(rng.random(600) < 0.7, y, 1 - y)
    same = np.where(rng.random(600) < 0.9, y, 1 - y)
    df = pd.DataFrame({"y": y, "a": bad, "b": good, "c": same, "seg": ["x"] * 580 + ["tiny"] * 20})
    result = compare_predictions(df, "y", "a", "b", ["seg"])
    assert result["overall"]["verdict"] == "B better"
    assert compare_predictions(df, "y", "b", "c")["overall"]["verdict"] == "no clear difference"
    assert any(s["verdict"] == "too few rows to judge" for s in result["segments"])
    with pytest.raises(ValueError):
        compare_predictions(df, "y", "a", "missing")


def test_batch_signals():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 500), "cat": rng.choice(["a", "b"], 500),
                        "y": rng.integers(0, 2, 500)})
    ref["p"] = ref["y"]
    cur = pd.DataFrame({"x": rng.normal(2, 1, 500), "cat": rng.choice(["a", "b"], 500),
                        "y": rng.integers(0, 2, 500)})
    cur["p"] = np.where(rng.random(500) < 0.6, cur["y"], 1 - cur["y"])
    cur.loc[:120, "cat"] = None
    result = run_batch(ref, cur, target="y", pred="p")
    kinds = {(a["alert_type"], a["metric"]) for a in result["alerts"]}
    assert ("DRIFT", "psi:x") in kinds and ("DATA_QUALITY", "missing_rate:cat") in kinds and ("PERFORMANCE", "accuracy") in kinds
    assert result["health_status"] == "CRITICAL"
    assert psi(ref["x"], ref["x"]) < 0.01
    assert run_batch(ref, ref.copy(), target="y", pred="p")["health_status"] == "HEALTHY"


def test_scheduler_with_fake_clock(tmp_path):
    path = str(tmp_path / "jobs.json")
    clock = {"now": 1000.0}
    job = scheduler.add_job(path, 1, "m", 1, 2, "hourly", now=clock["now"])
    ran = []
    execute = lambda j: ran.append(j["id"]) or "ok"
    assert scheduler.run_pending(path, execute, clock=lambda: clock["now"]) == []
    clock["now"] += 3600
    assert scheduler.run_pending(path, execute, clock=lambda: clock["now"]) == [(job["id"], "ok")]
    assert scheduler.run_pending(path, execute, clock=lambda: clock["now"]) == []      # not twice
    clock["now"] += 3600
    scheduler.run_pending(path, lambda j: 1 / 0, clock=lambda: clock["now"])
    assert scheduler.jobs_for(path, 1)[0]["last_status"] == "error: ZeroDivisionError"
    assert scheduler.jobs_for(path, 2) == []
    assert not scheduler.remove_job(path, 2, job["id"])                                # not the owner
    assert scheduler.remove_job(path, 1, job["id"])
    with pytest.raises(ValueError):
        scheduler.add_job(path, 1, "m", 1, 2, "every second")


def test_memory_confirm_match_delete(tmp_path):
    base = str(tmp_path)
    entry = memory.remember(base, 1, "Leaky flag", ["leakage:collections_flag", "drift:income", "junk"], "dropped it")
    assert entry["signals"] == ["drift:income", "leakage:collections_flag"]
    assert memory.match(base, 1, ["leakage:collections_flag"]) == []                   # not confirmed yet
    assert memory.confirm(base, 1, entry["id"])
    found = memory.match(base, 1, ["leakage:collections_flag", "drift:income", "drift:age"])
    assert found and '"collections_flag" was a leakage suspect' in found[0]["reasons"]
    assert memory.match(base, 2, ["leakage:collections_flag"]) == []                   # other user
    assert memory.match(base, 1, ["drift:zzz"]) == []
    assert not memory.delete(base, 2, entry["id"]) and memory.delete(base, 1, entry["id"])
    with pytest.raises(ValueError):
        memory.remember(base, 1, "t", [])


def test_memory_signals_from_graph():
    import json
    from engine.evidence.builder import build_graph
    here = os.path.dirname(os.path.abspath(__file__))
    graph = build_graph(json.load(open(os.path.join(here, "fixtures", "demo_report.json"))))
    signals = memory.signals_from_graph(graph)
    assert "leakage:collections_flag" in signals and "calibration:dataset" in signals
    assert not any(s.startswith("slice:") for s in signals)


# --- database / web -----------------------------------------------------------

@pytest.fixture
def world(tmp_path):
    """Two users, each with a model and two datasets."""
    rng = np.random.default_rng(3)
    with flask_app.app_context():
        db.create_all()
        out = []
        for i in range(2):
            u = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
            u.set_password("x")
            db.session.add(u)
            db.session.flush()
            ds = []
            for j, shift in enumerate((0, 3)):
                path = tmp_path / f"u{i}_{j}.csv"
                frame = pd.DataFrame({"x": rng.normal(shift, 1, 200), "y": rng.integers(0, 2, 200)})
                frame["p"] = frame["y"]
                frame.to_csv(path, index=False)
                d = Dataset(user_id=u.id, original_name=path.name, stored_name=path.name, upload_path=str(path))
                db.session.add(d)
                db.session.flush()
                ds.append(d.id)
            mid = f"m-{uuid.uuid4().hex[:8]}"
            db.session.add(MonitoredModel(model_id=mid, model_name="M", task_type="classification", owner=f"user:{u.id}"))
            out.append({"user": u.id, "model": mid, "datasets": ds})
        db.session.commit()
    yield out
    with flask_app.app_context():
        for w in out:
            m = MonitoredModel.query.filter_by(model_id=w["model"]).first()
            if m:
                Alert.query.filter_by(model_id=m.id).delete()
                MonitoringRun.query.filter_by(model_id=m.id).delete()
                ModelVersion.query.filter_by(model_id=m.id).delete()
                db.session.delete(m)
            Dataset.query.filter_by(user_id=w["user"]).delete()
            User.query.filter_by(id=w["user"]).delete()
        db.session.commit()


def client_for(uid):
    c = flask_app.test_client()
    with c.session_transaction() as s:
        s["_user_id"] = str(uid)
        s["_fresh"] = True
    return c


def test_registry_page_versions_and_stage(world):
    me = world[0]
    c = client_for(me["user"])
    for name in ("v1", "v2"):
        c.post(f"/models/{me['model']}/versions", data={"version_name": name})
    c.post(f"/models/{me['model']}/versions/v1/stage", data={"stage": "production"})
    c.post(f"/models/{me['model']}/versions/v2/stage", data={"stage": "production"})
    with flask_app.app_context():
        m = MonitoredModel.query.filter_by(model_id=me["model"]).first()
        stages = {v.version_name: registry.get_stage(v) for v in ModelVersion.query.filter_by(model_id=m.id)}
    assert stages == {"v1": "staging", "v2": "production"}
    html = c.get("/models/").get_data(as_text=True)
    assert me["model"] in html and world[1]["model"] not in html


def test_batch_run_stores_run_and_alerts(world):
    me = world[0]
    html = client_for(me["user"]).post(f"/models/{me['model']}/batch", data={
        "reference_id": me["datasets"][0], "current_id": me["datasets"][1]}).get_data(as_text=True)
    assert "CRITICAL" in html and "PSI" in html
    with flask_app.app_context():
        m = MonitoredModel.query.filter_by(model_id=me["model"]).first()
        assert MonitoringRun.query.filter_by(model_id=m.id).count() == 1
        assert Alert.query.filter_by(model_id=m.id, alert_type="DRIFT").count() == 1


def test_users_are_isolated(world):
    me, other = world
    c = client_for(me["user"])
    assert c.post(f"/models/{other['model']}/batch", data={
        "reference_id": other["datasets"][0], "current_id": other["datasets"][1]}).status_code == 404
    assert c.post(f"/models/{me['model']}/batch", data={
        "reference_id": other["datasets"][0], "current_id": me["datasets"][1]}).status_code == 404
    assert c.post(f"/models/{other['model']}/versions", data={"version_name": "x"}).status_code == 404
    assert c.post(f"/models/{me['model']}/schedule", data={
        "reference_id": other["datasets"][0], "current_id": me["datasets"][1], "interval": "daily"}).status_code == 404
    page = c.post("/models/compare", data={"dataset_id": other["datasets"][0], "target": "y",
                                           "pred_a": "p", "pred_b": "x"}).get_data(as_text=True)
    assert "Choose one of your datasets" in page and "95% CI" not in page


def test_cron_trigger_token_and_rate_limit(world, monkeypatch):
    me = world[0]
    monkeypatch.delenv("FEYNML_CRON_TOKEN", raising=False)
    anon = flask_app.test_client()
    assert anon.post("/models/cron/run-due").status_code == 404                        # disabled
    monkeypatch.setenv("FEYNML_CRON_TOKEN", "t" * 32)
    assert anon.post("/models/cron/run-due", headers={"X-FeynML-Cron-Token": "wrong"}).status_code == 403
    ops_routes._cron_calls.clear()
    path = paths.get_jobs_file()
    job = scheduler.add_job(path, me["user"], me["model"], me["datasets"][0], me["datasets"][1], "daily", now=0)
    try:
        response = anon.post("/models/cron/run-due", headers={"X-FeynML-Cron-Token": "t" * 32})
        assert response.status_code == 200
        assert any(r["job"] == job["id"] and r["status"].startswith("CRITICAL") for r in response.get_json()["results"])
        monkeypatch.setattr(ops_routes, "CRON_RATE_LIMIT", 1)
        assert anon.post("/models/cron/run-due", headers={"X-FeynML-Cron-Token": "t" * 32}).status_code == 429
    finally:
        scheduler.remove_job(path, me["user"], job["id"])
        ops_routes._cron_calls.clear()


def test_memory_pages(world):
    me = world[0]
    c = client_for(me["user"])
    c.post("/evidence/memory/remember", data={"title": "Case <b>1</b>", "signals": '["drift:x"]'})
    entries = memory.list_entries(paths.get_data_dir(), me["user"])
    assert len(entries) == 1
    html = c.get("/evidence/memory").get_data(as_text=True)
    assert "Case &lt;b&gt;1&lt;/b&gt;" in html
    assert "Case &lt;b&gt;1" not in client_for(world[1]["user"]).get("/evidence/memory").get_data(as_text=True)
    c.post(f"/evidence/memory/{entries[0]['id']}/confirm", data={"resolution": "retrained"})
    assert memory.list_entries(paths.get_data_dir(), me["user"])[0]["confirmed"]
    c.post(f"/evidence/memory/{entries[0]['id']}/delete")
    assert memory.list_entries(paths.get_data_dir(), me["user"]) == []


def test_create_all_keeps_existing_rows(tmp_path):
    """Upgrading = running create_all on an old database: old rows must survive."""
    from flask import Flask
    from webapp.extensions import db as ext_db
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name VARCHAR(120) NOT NULL, email VARCHAR(180) NOT NULL UNIQUE, "
                "password_hash VARCHAR(128) NOT NULL, joined_at DATETIME NOT NULL, created_at DATETIME NOT NULL)")
    con.execute("INSERT INTO users VALUES (1, 'old', 'old@example.com', 'h', '2024-01-01', '2024-01-01')")
    con.commit()
    con.close()
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{path}"
    ext_db.init_app(app)
    with app.app_context():
        ext_db.create_all()
    con = sqlite3.connect(path)
    assert con.execute("SELECT email FROM users").fetchall() == [("old@example.com",)]
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"monitored_models", "model_versions", "alerts"} <= tables
    con.close()
