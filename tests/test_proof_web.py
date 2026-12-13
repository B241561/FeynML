"""Generate-test download (web) and the desktop-only verify pages."""

import os
import subprocess
import sys
import textwrap
import uuid

import pytest

from webapp import app as flask_app
from webapp.extensions import db
from webapp.models import User

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def client():
    with flask_app.app_context():
        db.create_all()
        user = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        uid = user.id
    c = flask_app.test_client()
    with c.session_transaction() as session:
        session["_user_id"] = str(uid)
        session["_fresh"] = True
    yield c
    with flask_app.app_context():
        User.query.filter_by(id=uid).delete()
        db.session.commit()


def test_generate_test_download(client):
    response = client.post("/codebase/generate-test", data={
        "rule_id": "R3", "file": "features.py", "line": "4", "title": "t", "meta": '{"target": "churned"}'})
    assert response.status_code == 200
    assert "attachment" in response.headers["Content-Disposition"]
    body = response.get_data(as_text=True)
    assert "TARGET = 'churned'" in body
    compile(body, "x.py", "exec")


def test_generate_test_rejects_unsupported(client):
    assert client.post("/codebase/generate-test", data={"rule_id": "LLM", "file": "a.py"}).status_code == 400
    assert client.post("/codebase/generate-test", data={"rule_id": "R3", "file": "a.py", "meta": "{bad"}).status_code == 400


def test_generate_test_needs_login():
    assert flask_app.test_client().post("/codebase/generate-test", data={"rule_id": "R6"}).status_code in (302, 401)


def test_proof_pages_absent_on_web(client):
    assert client.get("/proof/verify").status_code == 404


DESKTOP_SCRIPT = textwrap.dedent(r'''
    import json, os, re, sys, uuid
    sys.path.insert(0, os.getcwd())
    from webapp import app
    from webapp.extensions import db
    from webapp.models import User
    project = sys.argv[1]
    with app.app_context():
        db.create_all()
        u = User(name="t", email=uuid.uuid4().hex + "@x.com"); u.set_password("x")
        db.session.add(u); db.session.commit(); uid = u.id
    c = app.test_client()
    with c.session_transaction() as s:
        s["_user_id"] = str(uid); s["_fresh"] = True
    same = {"Origin": "http://localhost"}
    diff = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-V = 0.9\n+V = 0.7\n"
    form = {"project_dir": project, "script": "train.py", "metric": "auc", "higher_is_better": "yes",
            "diff": diff, "python": sys.executable, "rule_id": "R1", "script_args": ""}
    out = {}
    out["get"] = c.get("/proof/verify").status_code
    out["cross_site"] = c.post("/proof/confirm", data=form, headers={"Origin": "http://evil.example"}).status_code
    out["no_origin"] = c.post("/proof/confirm", data=form).status_code
    page = c.post("/proof/confirm", data=form, headers=same).get_data(as_text=True)
    token = re.search(r'name="token" value="([^"]+)"', page).group(1)
    out["shows_diff"] = "+V = 0.7" in page and "train.py" in page
    out["unticked"] = "Tick the box" in c.post("/proof/run", data={**form, "token": token}, headers=same).get_data(as_text=True)
    result = c.post("/proof/run", data={**form, "token": token, "understand": "on"}, headers=same).get_data(as_text=True)
    out["verdict_worse"] = "worse" in result and "LOWER test score" in result
    out["chart"] = "proof-chart" in result
    again = c.post("/proof/run", data={**form, "token": token, "understand": "on"}, headers=same).get_data(as_text=True)
    out["reuse_refused"] = "already used" in again
    print(json.dumps(out))
''')


def test_desktop_verify_flow(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "train.py").write_text("V = 0.9\nimport json, os\njson.dump({'auc': V}, open(os.environ['FEYNML_METRICS_FILE'], 'w'))\n")
    script = tmp_path / "flow.py"
    script.write_text(DESKTOP_SCRIPT)
    env = {**os.environ, "FEYNML_DESKTOP_MODE": "true", "HOME": str(tmp_path / "home")}
    result = subprocess.run([sys.executable, str(script), str(project)], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-3000:]
    import json
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out == {"get": 200, "cross_site": 403, "no_origin": 403, "shows_diff": True, "unticked": True,
                   "verdict_worse": True, "chart": True, "reuse_refused": True}
