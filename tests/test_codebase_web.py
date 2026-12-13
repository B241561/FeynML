"""Codebase Investigator page: login, uploads, escaping, no stored source, no LLM without consent."""

import glob
import io
import os
import tempfile
import uuid
import zipfile

import pytest

from engine.codebase import pipeline
from webapp import app as flask_app
from webapp.extensions import db
from webapp.models import User
from webapp.routes import codebase_routes

LEAKY = (
    "import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\n"
    "from sklearn.model_selection import train_test_split\n"
    "df = pd.read_csv('d.csv')\ny = df['target']\nX = df.drop(columns=['target'])\n"
    "X = StandardScaler().fit_transform(X)\n"
    "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
)


@pytest.fixture
def user_id():
    with flask_app.app_context():
        db.create_all()
        user = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        uid = user.id
    codebase_routes._recent.clear()
    yield uid
    with flask_app.app_context():
        User.query.filter_by(id=uid).delete()
        db.session.commit()


def client_for(uid):
    client = flask_app.test_client()
    with client.session_transaction() as session:
        session["_user_id"] = str(uid)
        session["_fresh"] = True
    return client


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    buf.seek(0)
    return buf


def test_requires_login():
    client = flask_app.test_client()
    assert client.get("/codebase/").status_code in (302, 401)
    assert client.post("/codebase/investigate", data={"code": "x=1"}).status_code in (302, 401)


def test_form_renders_with_unchecked_consent(user_id):
    html = client_for(user_id).get("/codebase/").get_data(as_text=True)
    assert 'name="llm_consent"' in html
    assert 'name="llm_consent" id="llm_consent" checked' not in html


def test_zip_upload_finds_rule_and_lists_skipped(user_id):
    data = {"project_zip": (make_zip({"proj/train.py": LEAKY, "proj/data.csv": "a,b\n" * 200000}), "p.zip"),
            "problem": "accuracy is too good"}
    html = client_for(user_id).post("/codebase/investigate", data=data,
                                    content_type="multipart/form-data").get_data(as_text=True)
    assert "Rule R1" in html and "proj/train.py:7" in html
    assert "skipped" in html and "proj/data.csv" in html


def test_paste_never_calls_llm_without_consent(user_id, monkeypatch):
    called = []
    monkeypatch.setattr("engine.llm.groq_client.complete", lambda *a, **k: called.append(1) or "{}")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    client_for(user_id).post("/codebase/investigate", data={"code": LEAKY})
    assert called == []
    client_for(user_id).post("/codebase/investigate", data={"code": LEAKY, "llm_consent": "on"})
    assert called == [1]


def test_hostile_content_is_escaped(user_id):
    evil = LEAKY.replace("'target'", "'</script><script>alert(1)</script>'") + "# <img src=x onerror=alert(2)>\n"
    data = {"project_zip": (make_zip({"<b>evil</b>.py": evil}), "<svg onload=alert(3)>.zip"),
            "problem": "<script>alert(4)</script>"}
    html = client_for(user_id).post("/codebase/investigate", data=data,
                                    content_type="multipart/form-data").get_data(as_text=True)
    assert "<script>alert(" not in html
    assert "<img src=x" not in html and "<svg onload" not in html and "<b>evil</b>" not in html


def test_bad_zip_and_wrong_extension(user_id):
    client = client_for(user_id)
    html = client.post("/codebase/investigate", data={"project_zip": (io.BytesIO(b"not a zip"), "x.zip")},
                       content_type="multipart/form-data").get_data(as_text=True)
    assert "Not a readable zip" in html
    response = client.post("/codebase/investigate", data={"project_zip": (io.BytesIO(b"x"), "x.tar")},
                           content_type="multipart/form-data")
    assert response.status_code == 302


def test_source_is_not_persisted(user_id):
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "feynml_*")))
    marker = "UNIQUE_MARKER_" + uuid.uuid4().hex
    client_for(user_id).post("/codebase/investigate",
                             data={"project_zip": (make_zip({"m.py": f"{marker} = 1\n"}), "m.zip")},
                             content_type="multipart/form-data")
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "feynml_*"))) == before
    from engine import paths
    for folder in (paths.get_uploads_dir(), paths.get_reports_dir()):
        for path in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
            if os.path.isfile(path) and os.path.getsize(path) < 5_000_000:
                assert marker.encode() not in open(path, "rb").read()


def test_rate_limit(user_id, monkeypatch):
    monkeypatch.setattr(codebase_routes, "RATE_LIMIT", 2)
    client = client_for(user_id)
    for _ in range(2):
        assert client.post("/codebase/investigate", data={"code": "x = 1"}).status_code == 200
    assert client.post("/codebase/investigate", data={"code": "x = 1"}).status_code == 302


def test_pipeline_result_has_no_source():
    result = pipeline.analyze_source(LEAKY)
    assert "source" not in str(result.keys())
    assert all("source" not in f or f["source"] in ("rule", "llm") for f in result["findings"])
