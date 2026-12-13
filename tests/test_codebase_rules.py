"""Rule engine: one buggy and at least two correct snippets per rule."""

import textwrap

import pytest

from engine.codebase.mapper import map_project
from engine.codebase.rules import run_rules

HEAD = """
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression
import joblib
df = pd.read_csv("data.csv")
"""


def findings(tmp_path, files, rule):
    for name, code in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(code))
    project = map_project(str(tmp_path), list(files))
    return [f for f in run_rules(project) if f["rule_id"] == rule]


CASES = {
    "R1": (
        HEAD + """
y = df["target"]
X = df.drop(columns=["target"])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, random_state=0)
""", [
        HEAD + """
y = df["target"]
X = df.drop(columns=["target"])
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
""",
        HEAD + """
y = df["target"]
X = df.drop(columns=["target"])
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_train, y_train)
"""]),
    "R2": (
        HEAD + """
scaler = StandardScaler()
X_test = scaler.fit_transform(X_test)
""", [
        HEAD + "scaler = StandardScaler()\nscaler.fit(X_train)\nX_test = scaler.transform(X_test)\n",
        HEAD + "model = LogisticRegression()\nmodel.fit(X_train, y_train)\npreds = model.predict(X_test)\n"]),
    "R3": (
        HEAD + """
y = df["target"]
features = ["age", "income", "target"]
X = df[features]
""", [
        HEAD + 'y = df["target"]\nfeatures = ["age", "income"]\nX = df[features]\n',
        HEAD + 'y = df["target"]\nX = df.drop(columns=["target", "id"])\n']),
    "R5": (
        HEAD + 'X_train, X_test, y_train, y_test = train_test_split(X, y)\n', [
        HEAD + 'X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)\n',
        HEAD + 'df = df.sort_values("date")\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, shuffle=False)\n']),
    "R7": (
        HEAD + """
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
model = LogisticRegression()
model.fit(X_train, y_train)
joblib.dump(model, "model.pkl")
""", [
        HEAD + """
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
model = LogisticRegression()
model.fit(X_train, y_train)
joblib.dump({"model": model, "scaler": scaler}, "model.pkl")
""",
        HEAD + """
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
pipe.fit(X_train, y_train)
joblib.dump(pipe, "model.pkl")
"""]),
}


@pytest.mark.parametrize("rule", sorted(CASES))
def test_buggy_snippet_is_found(tmp_path, rule):
    found = findings(tmp_path, {"train.py": CASES[rule][0]}, rule)
    assert len(found) == 1, found
    assert found[0]["evidence"] and found[0]["line"]


@pytest.mark.parametrize("rule,index", [(r, i) for r in sorted(CASES) for i in range(2)])
def test_correct_snippets_are_clean(tmp_path, rule, index):
    assert findings(tmp_path, {"train.py": CASES[rule][1][index]}, rule) == []


def test_r3_drop_without_target(tmp_path):
    code = HEAD + 'y = df["target"]\nX = df.drop(columns=["id"])\n'
    assert len(findings(tmp_path, {"train.py": code}, "R3")) == 1


def test_r4_train_serve_skew(tmp_path):
    train = HEAD + "scaler = StandardScaler()\nX_train = scaler.fit_transform(X_train)\n"
    buggy = "import joblib\nmodel = joblib.load('m.pkl')\nprint(model.predict(rows))\n"
    fixed = ("import joblib\nmodel = joblib.load('m.pkl')\nscaler = joblib.load('s.pkl')\n"
             "print(model.predict(scaler.transform(rows)))\n")
    assert len(findings(tmp_path, {"train.py": train, "predict.py": buggy}, "R4")) == 1
    assert findings(tmp_path, {"train.py": train, "predict.py": fixed}, "R4") == []
    pipeline_train = HEAD + "pipe = make_pipeline(StandardScaler(), LogisticRegression())\npipe.fit(X, y)\n"
    assert findings(tmp_path, {"train.py": pipeline_train, "predict.py": buggy}, "R4") == []


def test_r6_requirements(tmp_path):
    code = "import pandas\n"
    assert len(findings(tmp_path, {"a.py": code, "requirements.txt": "pandas\nnumpy>=1\n"}, "R6")) == 1
    assert findings(tmp_path, {"a.py": code, "requirements.txt": "pandas==2.2.3\n"}, "R6") == []
    assert findings(tmp_path, {"a.py": "import os\n"}, "R6") == []
    assert len(findings(tmp_path, {"b.py": code}, "R6")) == 1


def test_inline_suppression_and_broken_files(tmp_path):
    code = HEAD + "X_tr, X_te, y_tr, y_te = train_test_split(X, y)  # feynml: ignore[R5]\n"
    assert findings(tmp_path, {"train.py": code}, "R5") == []
    files = {"broken.py": "def (:\n", "train.py": CASES["R5"][0]}
    assert len(findings(tmp_path, files, "R5")) == 1


def test_aliases_and_notebooks(tmp_path):
    import json
    cells = [{"cell_type": "markdown", "source": "# hi"},
             {"cell_type": "code", "source": ["%matplotlib inline\n", "from sklearn.model_selection import train_test_split as tts\n"]},
             {"cell_type": "code", "source": ["a, b, c, d = tts(X, y)\n"]}]
    (tmp_path / "nb.ipynb").write_text(json.dumps({"cells": cells}))
    project = map_project(str(tmp_path), ["nb.ipynb"])
    found = [f for f in run_rules(project) if f["rule_id"] == "R5"]
    assert len(found) == 1
    from engine.codebase.mapper import notebook_location
    assert notebook_location(project["files"]["nb.ipynb"], found[0]["line"]) == (2, 1)


def test_r1_inline_constructor(tmp_path):
    code = HEAD + """
y = df["target"]
X = df.drop(columns=["target"])
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
"""
    assert len(findings(tmp_path, {"train.py": code}, "R1")) == 1
