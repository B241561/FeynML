"""Generated tests fail on the buggy benchmark project and pass on the fixed one."""

import os
import subprocess
import sys

import pytest

from engine.codebase.pipeline import analyze_directory
from engine.proof.test_generator import UnsupportedFinding, generate_test, generated_filename

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUGGY = os.path.join(ROOT, "benchmark", "buggy_project")
FIXED = os.path.join(ROOT, "benchmark", "fixed_project")


def run_generated(source, project, monkeypatch):
    """Execute the generated module in-process and call every test_ function."""
    monkeypatch.setenv("FEYNML_PROJECT_ROOT", project)
    namespace = {"__name__": "generated"}
    exec(compile(source, "generated.py", "exec"), namespace)
    for name, func in namespace.items():
        if name.startswith("test_") and callable(func):
            func()


def buggy_findings():
    return [f for f in analyze_directory(BUGGY)["findings"] if f["source"] == "rule"]


@pytest.mark.parametrize("rule", ["R1", "R2", "R3", "R4", "R7"])
def test_generated_test_fails_on_buggy_and_passes_on_fixed(rule, monkeypatch):
    finding = next(f for f in buggy_findings() if f["rule_id"] == rule)
    source = generate_test(finding)
    with pytest.raises(AssertionError):
        run_generated(source, BUGGY, monkeypatch)
    run_generated(source, FIXED, monkeypatch)


def test_generated_file_runs_under_real_pytest(tmp_path):
    finding = next(f for f in buggy_findings() if f["rule_id"] == "R1")
    path = tmp_path / generated_filename(finding)
    path.write_text(generate_test(finding))
    env = {**os.environ, "FEYNML_PROJECT_ROOT": BUGGY}
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)]
    assert subprocess.run(cmd, env=env, capture_output=True, cwd=tmp_path).returncode == 1
    env["FEYNML_PROJECT_ROOT"] = FIXED
    assert subprocess.run(cmd, env=env, capture_output=True, cwd=tmp_path).returncode == 0


def test_r5_and_r6_templates(tmp_path, monkeypatch):
    (tmp_path / "t.py").write_text("from sklearn.model_selection import train_test_split\na, b = train_test_split(X)\n")
    (tmp_path / "requirements.txt").write_text("pandas>=2\n")
    r5 = {"rule_id": "R5", "source": "rule", "file": "t.py", "line": 2, "meta": {"time_ordered": False}}
    r6 = {"rule_id": "R6", "source": "rule", "file": "requirements.txt", "line": 1}
    for finding in (r5, r6):
        with pytest.raises(AssertionError):
            run_generated(generate_test(finding), str(tmp_path), monkeypatch)
    (tmp_path / "t.py").write_text("from sklearn.model_selection import train_test_split\na, b = train_test_split(X, random_state=0)\n")
    (tmp_path / "requirements.txt").write_text("pandas==2.2.3\n")
    for finding in (r5, r6):
        run_generated(generate_test(finding), str(tmp_path), monkeypatch)


def test_hostile_values_are_escaped(tmp_path, monkeypatch):
    evil = 'x"""\nimport os; os._exit(9)\n#'
    # Windows forbids the double quote in file names, so a hostile file name can only be
    # tested elsewhere. The hostile text in title/meta (the target) is tested on every platform.
    name = "a_b.py" if sys.platform == "win32" else 'a"""b.py'
    finding = {"rule_id": "R3", "source": "rule", "file": name, "line": 1, "title": evil,
               "meta": {"target": evil}}
    source = generate_test(finding)
    compile(source, "x.py", "exec")
    assert "\nimport os; os._exit(9)" not in source
    (tmp_path / name).write_text(f"FEATURES = [{evil!r}]\n")
    with pytest.raises(AssertionError):
        run_generated(source, str(tmp_path), monkeypatch)


def test_notebook_findings_are_supported(monkeypatch):
    project = os.path.join(ROOT, "benchmark", "holdout_notebook")
    finding = next(f for f in analyze_directory(project)["findings"] if f["rule_id"] == "R1")
    with pytest.raises(AssertionError):
        run_generated(generate_test(finding), project, monkeypatch)


def test_unsupported_findings():
    with pytest.raises(UnsupportedFinding):
        generate_test({"rule_id": "LLM", "source": "llm", "file": "a.py"})
    with pytest.raises(UnsupportedFinding):
        generate_test({"rule_id": "R6", "source": "rule", "file": "", "line": None})
