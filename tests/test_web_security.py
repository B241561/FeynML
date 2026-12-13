"""Web deployment: API authentication, per-user isolation, no model unpickling."""

import io
import pickle

import pytest
from flask import Flask
from flask_login import LoginManager

from webapp.extensions import db
from webapp.models import Alert, MonitoringRun, User
from webapp.routes.monitoring_routes import monitoring_bp
from webapp.services import model_loader

PROTECTED = [
    ("get", "/api/models"), ("post", "/api/models"), ("get", "/api/models/m1"),
    ("get", "/api/models/m1/versions"), ("post", "/api/models/m1/versions"),
    ("post", "/api/monitoring/config"), ("get", "/api/monitoring/config/m1"),
    ("post", "/api/monitoring/run"), ("get", "/api/monitoring/runs"),
    ("get", "/api/monitoring/runs/r1"), ("get", "/api/alerts"), ("get", "/api/alerts/a1"),
    ("post", "/api/alerts/a1/acknowledge"), ("post", "/api/alerts/a1/resolve"),
]


@pytest.fixture
def api():
    """A throwaway app with its own in-memory database; the real one is untouched."""
    app = Flask(__name__)
    app.config.update(SECRET_KEY="test", SQLALCHEMY_DATABASE_URI="sqlite://")
    db.init_app(app)
    manager = LoginManager(app)
    manager.user_loader(lambda uid: db.session.get(User, int(uid)))
    app.register_blueprint(monitoring_bp)
    with app.app_context():
        db.create_all()
        for name in ("alice", "bob"):
            user = User(name=name, email=f"{name}@example.com")
            user.set_password("x")
            db.session.add(user)
        db.session.commit()
    return app


def client_for(app, user_id):
    client = app.test_client()
    with client.session_transaction() as session:
        session["_user_id"] = str(user_id)
        session["_fresh"] = True
    return client


@pytest.mark.parametrize("method,url", PROTECTED)
def test_anonymous_requests_are_rejected(api, method, url):
    assert getattr(api.test_client(), method)(url, json={}).status_code == 401


def test_the_list_of_protected_routes_is_complete(api):
    rules = [r for r in api.url_map.iter_rules() if str(r).startswith("/api/")]
    assert sum(len(r.methods - {"HEAD", "OPTIONS"}) for r in rules) == len(PROTECTED)


def test_a_user_cannot_see_or_change_another_users_data(api):
    alice = client_for(api, 1)
    created = alice.post("/api/models", json={
        "model_id": "m1", "model_name": "n", "task_type": "classification",
        "owner": "user:2", "metadata": {"k": "v"}})
    assert created.status_code == 201
    assert created.get_json()["owner"] == "user:1"
    assert alice.get("/api/models/m1").get_json()["metadata"] == {"k": "v"}
    alice.post("/api/models/m1/versions", json={"version_name": "v1"})
    run_id = alice.post("/api/monitoring/run", json={"model_id": "m1"}).get_json()["run_id"]
    with api.app_context():
        run = MonitoringRun.query.filter_by(run_id=run_id).one()
        db.session.add(Alert(alert_id="a1", model_id=run.model_id, run_id=run.id,
                             alert_type="DRIFT", severity="HIGH", metric="PSI"))
        db.session.commit()

    bob = client_for(api, 2)
    assert bob.get("/api/models").get_json() == []
    for url in ("/api/monitoring/runs", "/api/alerts", "/api/alerts?model_id=m1",
                "/api/monitoring/runs?version_id=m1_v1"):
        assert bob.get(url).get_json() == [], url
    for url in ("/api/models/m1", "/api/models/m1/versions", "/api/monitoring/config/m1",
                f"/api/monitoring/runs/{run_id}", "/api/alerts/a1"):
        assert bob.get(url).status_code == 404, url
    assert bob.post("/api/models/m1/versions", json={"version_name": "v2"}).status_code == 404
    assert bob.post("/api/monitoring/run", json={"model_id": "m1"}).status_code == 404
    assert bob.post("/api/alerts/a1/resolve").status_code == 404
    assert bob.post("/api/alerts/a1/acknowledge").status_code == 404

    assert len(alice.get("/api/alerts").get_json()) == 1
    assert len(alice.get("/api/monitoring/runs").get_json()) == 1
    assert alice.post("/api/alerts/a1/resolve").status_code == 200


class _Marker:
    """Unpickling this would fail the test."""
    def __reduce__(self):
        return (pytest.fail, ("the uploaded file was unpickled",))


def test_web_mode_never_unpickles(monkeypatch, tmp_path):
    monkeypatch.delenv("FEYNML_DESKTOP_MODE", raising=False)
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_Marker()))
    with pytest.raises(PermissionError, match="Desktop Edition"):
        model_loader.load_model(str(path))


def test_web_mode_refuses_model_upload(monkeypatch, tmp_path):
    from webapp import app as flask_app

    monkeypatch.delenv("FEYNML_DESKTOP_MODE", raising=False)
    monkeypatch.setitem(flask_app.config, "LOGIN_DISABLED", True)
    monkeypatch.setitem(flask_app.config, "UPLOAD_FOLDER", str(tmp_path))
    client = flask_app.test_client()

    response = client.post("/upload-model", data={
        "model_file": (io.BytesIO(pickle.dumps(_Marker())), "evil.pkl")})

    assert response.status_code == 302
    assert list(tmp_path.iterdir()) == []
    with client.session_transaction() as session:
        assert "model_filename" not in session
        assert "Desktop Edition" in str(session["_flashes"])
