"""First-run experience: friendly errors, no tracebacks, owned datasets only."""

import io
import uuid

import pytest

from webapp import app as flask_app
from webapp.extensions import db
from webapp.models import Dataset, User


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(flask_app.config, "UPLOAD_FOLDER", str(tmp_path))
    with flask_app.app_context():
        db.create_all()
        user = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        uid = user.id
    c = flask_app.test_client()
    with c.session_transaction() as s:
        s["_user_id"] = str(uid)
        s["_fresh"] = True
    c.user_id = uid
    return c


def flashes(client):
    with client.session_transaction() as s:
        return " ".join(m for _, m in s.get("_flashes", []))


@pytest.mark.parametrize("content,expected", [
    (b"", "empty"),
    (b"onlyonecolumn\n1\n", "at least two columns"),
    (b"\xff\xfe\x00bad", "UTF-8"),
])
def test_bad_uploads_get_plain_messages(client, content, expected):
    client.post("/upload", data={"dataset": (io.BytesIO(content), "d.csv")})
    message = flashes(client)
    assert expected in message
    assert "Traceback" not in message and "Error(" not in message


def test_wrong_file_type(client):
    client.post("/upload", data={"dataset": (io.BytesIO(b"x"), "d.exe")})
    assert "CSV or JSON" in flashes(client)


def test_missing_column_is_caught_before_the_run(client):
    client.post("/upload", data={"dataset": (io.BytesIO(b"a,b\n1,2\n"), "d.csv")})
    response = client.post("/run_analysis", data={"target_col": "nope"})
    assert response.status_code == 302
    assert "not in the file: nope" in flashes(client)


def test_unknown_page_and_server_error_show_no_details(client, monkeypatch):
    page = client.get("/no-such-page")
    assert page.status_code == 404 and "does not exist" in page.get_data(as_text=True)

    import sys
    app_module = sys.modules["webapp.app"]

    def boom():
        raise RuntimeError("secret internal detail")

    real_render = app_module.render_template
    monkeypatch.setitem(flask_app.config, "TESTING", False)  # behave like production
    monkeypatch.setitem(flask_app.config, "PROPAGATE_EXCEPTIONS", False)
    monkeypatch.setattr(app_module, "render_template",
                        lambda name, **kw: boom() if name == "saved_reports.html"
                        else real_render(name, **kw))
    response = client.get("/saved-reports")
    body = response.get_data(as_text=True)
    assert response.status_code == 500
    assert "secret internal detail" not in body and "Traceback" not in body


def test_analysis_pages_cannot_use_another_users_dataset(client):
    with flask_app.app_context():
        other = User(name="o", email=f"{uuid.uuid4().hex}@example.com")
        other.set_password("x")
        db.session.add(other)
        db.session.commit()
        ds = Dataset(user_id=other.id, original_name="theirs.csv", stored_name="t.csv",
                     upload_path="/nonexistent/t.csv")
        db.session.add(ds)
        db.session.commit()
        ds_id = ds.id
    client.post("/analysis/leakage/run", data={"dataset_id": ds_id, "target_col": "y"})
    assert "Dataset not found" in flashes(client)


def test_analysis_page_has_an_empty_state(client):
    page = client.get("/analysis/leakage").get_data(as_text=True)
    assert "You have no datasets yet" in page
