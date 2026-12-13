"""Runner: desktop-only, single-use tokens, isolated copy, env allowlist, timeouts."""

import os
import subprocess
import sys
import time

import pytest

from engine.proof import runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setenv("FEYNML_DESKTOP_MODE", "true")
    runner._tokens.clear()


def test_refused_outside_desktop(monkeypatch):
    monkeypatch.delenv("FEYNML_DESKTOP_MODE", raising=False)
    with pytest.raises(runner.RunRefused):
        runner.create_confirmation({"a": 1})
    with pytest.raises(runner.RunRefused):
        runner.execute([sys.executable, "-c", "print(1)"], cwd=".", env={})


def test_tokens_are_single_use_bound_and_expire(desktop):
    action = {"kind": "test", "x": 1}
    token = runner.create_confirmation(action)
    runner.consume_confirmation(token, action)
    with pytest.raises(runner.RunRefused, match="already used"):
        runner.consume_confirmation(token, action)
    token = runner.create_confirmation(action)
    with pytest.raises(runner.RunRefused, match="changed"):
        runner.consume_confirmation(token, {"kind": "test", "x": 2})
    with pytest.raises(runner.RunRefused):          # a mismatch also burns the token
        runner.consume_confirmation(token, action)
    token = runner.create_confirmation(action, now=1000)
    with pytest.raises(runner.RunRefused, match="expired"):
        runner.consume_confirmation(token, action, now=1000 + runner.TOKEN_TTL_SECONDS + 1)
    with pytest.raises(runner.RunRefused):
        runner.consume_confirmation(None, action)


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs admin on Windows")
def test_copy_skips_symlinks_and_junk(tmp_path):
    src = tmp_path / "src"
    (src / ".git").mkdir(parents=True)
    (src / ".git" / "HEAD").write_text("x")
    (src / "a.py").write_text("print(1)")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.symlink(outside, src / "link.txt")
    os.symlink(tmp_path, src / "linkdir")
    dest = runner.copy_project(str(src), str(tmp_path / "copy"))
    assert sorted(os.listdir(dest)) == ["a.py"]


def test_env_allowlist_drops_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret")
    monkeypatch.setenv("SECRET_KEY", "secret")
    env = runner.safe_env({"FEYNML_PROJECT_ROOT": "/p"})
    assert "GROQ_API_KEY" not in env and "SECRET_KEY" not in env
    assert env["FEYNML_PROJECT_ROOT"] == "/p" and "PATH" in env


def test_timeout_kills_process_tree(desktop, tmp_path):
    marker = tmp_path / "child_alive"
    (tmp_path / "child.py").write_text(f"import time\ntime.sleep(3)\nopen({str(marker)!r}, 'w').write('x')\n")
    (tmp_path / "parent.py").write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(tmp_path / 'child.py')!r}])\n"
        "time.sleep(30)\n")
    start = time.time()
    result = runner.execute([sys.executable, str(tmp_path / "parent.py")], cwd=str(tmp_path), env=runner.safe_env(), timeout=1)
    assert result["timed_out"] and time.time() - start < 10
    time.sleep(3.5)
    assert not marker.exists(), "grandchild survived the timeout"


def test_output_is_capped(desktop, tmp_path):
    result = runner.execute([sys.executable, "-c", "print('x' * 500000)"], cwd=str(tmp_path), env=runner.safe_env())
    assert len(result["stdout"]) < runner.MAX_OUTPUT_BYTES + 200 and "truncated" in result["stdout"]


def test_never_uses_frozen_exe(monkeypatch, tmp_path):
    fake = tmp_path / "FeynML.exe"
    fake.write_text("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake))
    assert os.path.realpath(runner.find_user_python()) != os.path.realpath(str(fake))
    assert os.path.realpath(runner.find_user_python(str(fake))) != os.path.realpath(str(fake))


def test_run_generated_test_end_to_end(desktop):
    from engine.codebase.pipeline import analyze_directory
    from engine.proof.test_generator import generate_test
    buggy = os.path.join(ROOT, "benchmark", "buggy_project")
    finding = next(f for f in analyze_directory(buggy)["findings"] if f["rule_id"] == "R3")
    source = generate_test(finding)
    token = runner.create_confirmation({"kind": "test", "project": os.path.realpath(buggy), "test": source})
    result = runner.run_generated_test(token, buggy, source, "test_r3.py")
    assert result["passed"] is False and "target" in result["stdout"]


def test_web_app_never_imports_runner():
    env = {k: v for k, v in os.environ.items() if k != "FEYNML_DESKTOP_MODE"}
    code = ("import sys, webapp.app; "
            "bad = [m for m in ('engine.proof.runner', 'engine.proof.verifier', 'webapp.routes.proof_routes') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr[-2000:]
