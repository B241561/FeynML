"""Debug off, chatbot access and limits, report ownership, upload size."""

import io
import json
import sys
import uuid

import pytest

from webapp import app as flask_app
from webapp.extensions import db
from webapp.models import Analysis, User
from webapp.routes import chatbot_routes

app_module = sys.modules["webapp.app"]


@pytest.fixture
def users():
    """Two throwaway users in the app database, removed afterwards."""
    with flask_app.app_context():
        db.create_all()  # another test module drops all tables
        made = []
        for _ in range(2):
            user = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
            user.set_password("x")
            db.session.add(user)
            made.append(user)
        db.session.commit()
        ids = [u.id for u in made]
    yield ids
    with flask_app.app_context():
        Analysis.query.filter(Analysis.user_id.in_(ids)).delete()
        User.query.filter(User.id.in_(ids)).delete()
        db.session.commit()


def client_for(user_id):
    client = flask_app.test_client()
    with client.session_transaction() as session:
        session["_user_id"] = str(user_id)
        session["_fresh"] = True
        session["filename"] = "x.csv"
    return client


def test_debug_is_off_by_default():
    assert flask_app.debug is False


def test_chatbot_needs_login():
    response = flask_app.test_client().post("/api/chatbot/message", json={"message": "hi"})
    assert response.status_code == 401


def test_chatbot_is_rate_limited_and_hides_errors(users, monkeypatch):
    monkeypatch.setattr(chatbot_routes, "GROQ_API_KEY", "k")

    def boom(*args):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(chatbot_routes, "get_groq_response", boom)
    chatbot_routes._recent_messages.clear()
    client = client_for(users[0])

    for _ in range(chatbot_routes.RATE_LIMIT):
        response = client.post("/api/chatbot/message", json={"message": "hi"})
        assert response.status_code == 500
    body = response.get_data(as_text=True)
    assert "secret internal detail" not in body and "Traceback" not in body

    assert client.post("/api/chatbot/message", json={"message": "hi"}).status_code == 429
    assert client_for(users[1]).post("/api/chatbot/message", json={"message": "hi"}).status_code == 500


def test_phase4_report_is_only_visible_to_its_owner(users, monkeypatch):
    with flask_app.app_context():
        db.session.add(Analysis(user_id=users[0], dataset_name="d", report_id="own-test"))
        db.session.commit()
    monkeypatch.setattr("webapp.routes.phase4_routes.get_report",
                        lambda rid: {"json": {"report_id": rid, "results": {}, "dataset": {}}})
    url = "/analysis/reports/phase4/own-test"
    assert client_for(users[0]).get(url).status_code == 200
    assert client_for(users[1]).get(url).status_code == 404


def test_another_users_run_cannot_be_seen_or_claimed(users, monkeypatch, tmp_path):
    report = tmp_path / "report_1.json"
    report.write_text(json.dumps({}))
    runner = app_module.get_runner()
    for name, value in [("status", "completed"), ("report_path", str(report)),
                        ("owner_id", users[0]), ("logs", ["private"])]:
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(app_module.storage, "report_json_path", lambda rid: str(report))

    other = client_for(users[1])
    status = other.get("/analysis-status").get_json()
    assert status["report_id"] is None and status["logs"] == []
    response = other.get("/dashboard/report_1")
    assert response.status_code == 302 and "saved-reports" in response.location
    assert client_for(users[0]).get("/analysis-status").get_json()["report_id"] == "report_1"


def test_chart_data_never_comes_from_another_users_upload(users, monkeypatch, tmp_path):
    from flask_login import login_user

    (tmp_path / "theirs.csv").write_text("a\n1\n")
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", str(tmp_path))
    app_module._df_cache.clear()
    with flask_app.test_request_context():
        login_user(db.session.get(User, users[1]))
        df, error = app_module._get_df("none", x_col="a")
    assert df is None and "No dataset files" in error


def test_oversize_upload_gets_a_friendly_page(users, monkeypatch):
    assert flask_app.config["MAX_CONTENT_LENGTH"] == app_module.MAX_WEB_UPLOAD_BYTES
    monkeypatch.setitem(flask_app.config, "MAX_CONTENT_LENGTH", 1024 * 1024)
    response = client_for(users[0]).post(
        "/upload", data={"dataset": (io.BytesIO(b"a" * 2_000_000), "big.csv")})
    assert response.status_code == 413
    assert "too large" in response.get_data(as_text=True)
