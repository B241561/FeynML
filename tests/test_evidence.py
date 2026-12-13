"""Evidence graph: explicit links only, neutral relations, validated summaries, owner-scoped page."""

import json
import os
import shutil
import uuid

import pytest

from engine.evidence.builder import build_graph
from engine.evidence.models import Edge, EvidenceGraph, Node
from engine.evidence.report import build_summary, template_summary, validate, evidence_items

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = json.load(open(os.path.join(HERE, "fixtures", "demo_report.json")))
CODE = {"findings": [{"rule_id": "R3", "title": "Target column used as a feature", "file": "train.py", "line": 3,
                      "severity": "CRITICAL", "evidence": 'FEATURES = ["income", "collections_flag", "incomeX"]',
                      "source": "rule", "meta": {"target": "defaulted"}}]}


def test_models_validate_and_roundtrip():
    with pytest.raises(ValueError):
        Node(id="x", kind="weird", label="x")
    g = EvidenceGraph()
    g.add_node(Node(id="a", kind="feature", label="a"))
    with pytest.raises(ValueError):
        Edge("a", "a", "causes")
    with pytest.raises(KeyError):
        g.add_edge(Edge("a", "missing", "flags"))
    assert EvidenceGraph.from_dict(g.to_dict()).to_dict() == g.to_dict()


def test_demo_report_graph():
    g = build_graph(REPORT)
    assert ("issue:leakage:collections_flag", "feature:collections_flag", "flags") in {(e.source, e.target, e.relation) for e in g.edges}
    assert "issue:drift:income" in g.nodes and g.nodes["issue:drift:income"].facts["psi"] > 0.25
    assert all(e.relation in ("flags", "mentions", "located_in", "refers_to", "based_on") for e in g.edges)


def test_code_links_are_exact_matches_only():
    g = build_graph(REPORT, CODE)
    mentions = {e.target for e in g.edges if e.relation == "mentions"}
    assert mentions == {"feature:income", "feature:collections_flag"}     # not "incomeX", not the unknown target
    assert ("code:R3:train.py:3", "file:train.py", "located_in") in {(e.source, e.target, e.relation) for e in g.edges}


def test_code_only_graph_has_no_feature_links():
    g = build_graph(None, CODE)
    assert not [e for e in g.edges if e.relation == "mentions"]


def test_template_summary_is_neutral_and_cited():
    g = build_graph(REPORT, CODE)
    text = template_summary(g)
    assert "[1]" in text and "not proof" in text
    assert "caused" not in text.replace("not proof that one caused", "")
    assert validate(text, evidence_items(g)) is None


def test_validation_rejects_bad_citations_and_numbers():
    g = build_graph(REPORT)
    items = evidence_items(g)
    psi = g.nodes["issue:drift:income"].facts["psi"]
    n = next(i["n"] for i in items if i["id"] == "issue:drift:income")
    assert validate(f"Income drifted strongly (PSI {psi}) [{n}].", items) is None
    assert validate("Income drifted [999].", items).startswith("cites evidence")
    assert validate("Income drifted.", items) == "no citations"
    assert validate(f"Income PSI is 7.77 [{n}].", items).startswith("states a number")


def test_llm_summary_falls_back_on_invention():
    g = build_graph(REPORT)
    result = build_summary(g, use_llm=True, llm=lambda s, u: "Accuracy fell by 42% [1].")
    assert result["source"] == "template" and "42" in result["rejected_reason"]
    good = build_summary(g, use_llm=True, llm=lambda s, u: "Leakage was flagged on collections_flag [1].")
    assert good["source"] == "llm" and good["markdown"].startswith("# FeynML evidence summary")


def test_empty_graph_summary():
    assert "No issues" in build_summary(EvidenceGraph())["summary"]


# --- web page ---------------------------------------------------------------

from webapp import app as flask_app  # noqa: E402
from webapp.extensions import db  # noqa: E402
from webapp.models import Analysis, User  # noqa: E402
from engine import paths  # noqa: E402


@pytest.fixture
def two_users():
    with flask_app.app_context():
        db.create_all()
        users = []
        for _ in range(2):
            u = User(name="t", email=f"{uuid.uuid4().hex}@example.com")
            u.set_password("x")
            db.session.add(u)
            users.append(u)
        db.session.commit()
        rid = "evtest_" + uuid.uuid4().hex
        db.session.add(Analysis(user_id=users[0].id, dataset_name="loan_demo.csv", report_id=rid, status="COMPLETED"))
        db.session.commit()
        ids = [u.id for u in users]
    path = os.path.join(paths.get_reports_dir(), rid + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copy(os.path.join(HERE, "fixtures", "demo_report.json"), path)
    yield ids, rid
    os.remove(path)
    with flask_app.app_context():
        Analysis.query.filter_by(report_id=rid).delete()
        User.query.filter(User.id.in_(ids)).delete()
        db.session.commit()


def client_for(uid):
    c = flask_app.test_client()
    with c.session_transaction() as s:
        s["_user_id"] = str(uid)
        s["_fresh"] = True
    return c


def test_page_builds_graph_for_owner_only(two_users):
    (owner, other), rid = two_users
    html = client_for(owner).post("/evidence/build", data={"report_id": rid}).get_data(as_text=True)
    assert "evidence-graph" in html and "collections_flag" in html and "edge-list" in html
    response = client_for(other).post("/evidence/build", data={"report_id": rid})
    assert response.status_code == 302
    assert "collections_flag" not in client_for(other).get("/evidence/").get_data(as_text=True)


def test_page_requires_login():
    assert flask_app.test_client().get("/evidence/").status_code in (302, 401)
