"""Verifier: strict patching inside the project, metric contract, verdicts."""

import os
import sys
import textwrap

import pytest

from engine.proof import runner, verifier
from engine.proof.verifier import PatchError, apply_diff, verdict

SCRIPT = textwrap.dedent("""
    import json, os
    LEAK = True
    score = 0.99 if LEAK else 0.80
    json.dump({"test_auc": score}, open(os.environ["FEYNML_METRICS_FILE"], "w"))
""").lstrip()
DIFF = textwrap.dedent("""
    --- a/train.py
    +++ b/train.py
    @@ -1,3 +1,3 @@
     import json, os
    -LEAK = True
    +LEAK = False
     score = 0.99 if LEAK else 0.80
""").lstrip()


@pytest.fixture
def project(tmp_path):
    (tmp_path / "train.py").write_text(SCRIPT)
    return tmp_path


def test_apply_diff_strict(project):
    assert apply_diff(str(project), DIFF) == ["train.py"]
    assert "LEAK = False" in (project / "train.py").read_text()
    with pytest.raises(PatchError, match="does not match"):
        apply_diff(str(project), DIFF)               # context no longer matches


@pytest.mark.parametrize("path", ["../evil.py", "/etc/passwd", "C:/x.py", "a/../../x.py", "missing.py"])
def test_apply_diff_rejects_paths_outside_project(project, path):
    bad = DIFF.replace("a/train.py", path).replace("b/train.py", path)
    with pytest.raises(PatchError):
        apply_diff(str(project), bad)


def test_apply_diff_rejects_garbage(project):
    for text in ["", "hello", "--- a/train.py\n+++ b/train.py\n", "--- a/train.py\n+++ b/train.py\n@@ -1,9 +1,9 @@\n x\n"]:
        with pytest.raises(PatchError):
            apply_diff(str(project), text)


def r(v, p=None):
    return {"value": v, "problem": p}


def test_verdicts():
    assert verdict([r(.8), r(.8)], [r(.9), r(.9)]) == "verified"
    assert verdict([r(.8), r(.8)], [r(.7), r(.7)]) == "worse"
    assert verdict([r(.8), r(.8)], [r(.802), r(.802)]) == "no change"
    assert verdict([r(.8), r(.9)], [r(.9), r(.9)]) == "inconclusive"
    assert verdict([r(.8), r(None, "crash")], [r(.9), r(.9)]) == "failed"
    assert verdict([r(.8), r(.8)], [r(.7), r(.7)], higher_is_better=False) == "verified"


def test_verify_fix_end_to_end_with_leakage_note(project, monkeypatch):
    monkeypatch.setenv("FEYNML_DESKTOP_MODE", "true")
    action = verifier.verify_action(str(project), "train.py", DIFF, "test_auc")
    token = runner.create_confirmation(action)
    result = verifier.verify_fix(token, str(project), "train.py", DIFF, "test_auc", rule_id="R1",
                                 python=sys.executable)
    assert result["verdict"] == "worse"                    # the score drops once leakage is removed
    assert "LOWER test score is the expected" in result["note"]
    assert [x["value"] for x in result["before"]] == [0.99, 0.99]
    assert "LEAK = True" in (project / "train.py").read_text()   # the original is untouched
    with pytest.raises(runner.RunRefused):                       # token was single use
        verifier.verify_fix(token, str(project), "train.py", DIFF, "test_auc")


def test_missing_metric_is_failed(project, monkeypatch):
    monkeypatch.setenv("FEYNML_DESKTOP_MODE", "true")
    (project / "train.py").write_text("print('no metrics')\n")
    diff = "--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-print('no metrics')\n+print('still none')\n"
    action = verifier.verify_action(str(project), "train.py", diff, "auc")
    result = verifier.verify_fix(runner.create_confirmation(action), str(project), "train.py", diff, "auc",
                                 python=sys.executable)
    assert result["verdict"] == "failed"
    assert result["before"][0]["problem"] == "did not write FEYNML_METRICS_FILE"
