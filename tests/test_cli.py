"""feynml-check CLI: exit codes, formats, suppression, ignore list, no Flask import."""

import io
import json
import os
import subprocess
import sys
import zipfile

from engine.codebase.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUGGY = os.path.join(ROOT, "benchmark", "buggy_project")
FIXED = os.path.join(ROOT, "benchmark", "fixed_project")


def run(args, capsys):
    code = main(args)
    return code, capsys.readouterr()


def test_exit_codes(capsys, tmp_path):
    assert run([BUGGY], capsys)[0] == 1
    assert run([FIXED], capsys)[0] == 0
    assert run([BUGGY, "--fail-on", "CRITICAL", "--ignore", "R3"], capsys)[0] == 0
    assert run([str(tmp_path / "missing")], capsys)[0] == 2
    assert run([BUGGY, "--ignore", "R99"], capsys)[0] == 2
    assert run([BUGGY, "--format", "xml"], capsys)[0] == 2
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    assert run([str(bad)], capsys)[0] == 2


def test_json_and_sarif(capsys, tmp_path):
    code, out = run([BUGGY, "--format", "json"], capsys)
    data = json.loads(out.out)
    assert {f["rule_id"] for f in data["findings"]} == {"R1", "R2", "R3", "R4", "R7"}
    target = tmp_path / "out.sarif"
    run([BUGGY, "--format", "sarif", "--output", str(target)], capsys)
    sarif = json.loads(target.read_text())
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) == 5 and all(r["locations"][0]["physicalLocation"]["region"]["startLine"] for r in results)
    assert {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]} >= {"R1", "R7"}


def test_inline_suppression(capsys, tmp_path):
    (tmp_path / "train.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "a, b = train_test_split(X)  # feynml: ignore[R5]\n")
    (tmp_path / "requirements.txt").write_text("scikit-learn==1.5.2\n")
    code, out = run([str(tmp_path), "--fail-on", "LOW", "--format", "json"], capsys)
    assert code == 0 and json.loads(out.out)["findings"] == []


def test_zip_input(capsys, tmp_path):
    archive = tmp_path / "p.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in os.listdir(BUGGY):
            path = os.path.join(BUGGY, name)
            if os.path.isfile(path):
                z.write(path, name)
    code, out = run([str(archive), "--format", "json"], capsys)
    assert code == 1 and json.loads(out.out)["findings"]


def test_cli_does_not_import_flask():
    code = ("import sys; sys.argv=['x', %r, '--format', 'json']; import engine.codebase.cli as c; "
            "rc = c.main(sys.argv[1:]); "
            "bad=[m for m in sys.modules if m == 'flask' or m.startswith('flask.') or m.startswith('webapp.app')]; "
            "sys.stderr.write(repr(bad)); sys.exit(9 if bad else rc)") % BUGGY
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr[-2000:]


def test_wrapper_script_runs():
    result = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "feynml-check"), FIXED],
                            capture_output=True, text=True)
    assert result.returncode == 0 and "0 finding(s)" in result.stdout
