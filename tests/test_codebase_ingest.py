"""Adversarial tests for engine/codebase/ingest.py."""

import io
import os
import stat
import struct
import zipfile

import pytest

from engine import health
from engine.codebase import ingest


def make_zip(tmp_path, entries, compression=zipfile.ZIP_DEFLATED, name="p.zip"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", compression) as archive:
        for entry, data in entries:
            archive.writestr(entry, data)
    return path


def rejected(path, message):
    with ingest.ingest_zip(path) as result:
        root = result.root
        assert not result.ok and result.kept == []
        assert message in result.errors[0], result.errors
    assert not os.path.exists(root)


def test_normal_project(tmp_path):
    path = make_zip(tmp_path, [("proj/train.py", "x = 1\n"), ("proj/sub/util.py", ""),
                               ("proj/requirements.txt", "numpy\n"), ("proj/data.csv", "a\n1\n")])
    with ingest.ingest_zip(path) as result:
        root = result.root
        assert result.ok and result.skipped == []
        assert sorted(result.kept) == ["proj/data.csv", "proj/requirements.txt",
                                       "proj/sub/util.py", "proj/train.py"]
        assert open(os.path.join(root, "proj", "train.py")).read() == "x = 1\n"
    assert not os.path.exists(root)


@pytest.mark.parametrize("entry,message", [
    ("../evil.py", "zip-slip"), ("a/../../evil.py", "zip-slip"), ("..\\evil.py", "zip-slip"),
    ("/etc/evil.py", "Absolute path"), ("C:/evil.py", "Absolute path"),
    ("C:\\evil.py", "Absolute path"), ("\\\\server\\share\\evil.py", "Absolute path"),
])
def test_paths_that_escape_are_rejected(tmp_path, entry, message):
    info = zipfile.ZipInfo("placeholder")
    info.filename = entry
    rejected(make_zip(tmp_path, [("ok.py", ""), (info, "bad")]), message)
    assert not (tmp_path / "evil.py").exists()


@pytest.mark.parametrize("mode,message", [(stat.S_IFLNK, "Symbolic link"),
                                          (stat.S_IFCHR, "Special file")])
def test_links_and_special_files_are_rejected(tmp_path, mode, message):
    info = zipfile.ZipInfo("link")
    info.external_attr = (mode | 0o777) << 16
    rejected(make_zip(tmp_path, [(info, "/etc/passwd")]), message)


def test_compression_bomb(tmp_path):
    rejected(make_zip(tmp_path, [("big.py", b"0" * 2_000_000)]), "compression ratio")


def test_total_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "MAX_TOTAL_BYTES", 150)
    rejected(make_zip(tmp_path, [("a.py", "a" * 100), ("b.py", "b" * 100)]), "Extracted size")


def test_header_that_lies_about_the_size_is_not_trusted(tmp_path):
    path = make_zip(tmp_path, [("a.py", "a" * 5000)])
    raw = path.read_bytes().replace(struct.pack("<I", 5000), struct.pack("<I", 10))
    path.write_bytes(raw)
    rejected(path, "Not a readable zip")


@pytest.mark.parametrize("limit", ["MAX_FILE_COUNT", "MAX_ENTRY_COUNT"])
def test_too_many_files(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(ingest, limit, 3)
    with pytest.raises(AssertionError):
        rejected(make_zip(tmp_path, [("a.py", "")]), "x")   # one file is fine
    path = make_zip(tmp_path, [(f"{i}.py", "") for i in range(4)])
    with ingest.ingest_zip(path) as result:
        assert not result.ok and result.kept == []


def test_archive_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "MAX_ZIP_BYTES", 10)
    rejected(make_zip(tmp_path, [("a.py", "x")]), "larger than")


def test_corrupt_and_missing_files(tmp_path):
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    rejected(tmp_path / "bad.zip", "Not a readable zip")
    rejected(tmp_path / "absent.zip", "Could not read")


def test_unwanted_files_are_skipped_with_reasons(tmp_path):
    nested = io.BytesIO()
    zipfile.ZipFile(nested, "w").close()
    unwanted = [".git/config", "node_modules/x.js", "venv/a.py", "p/.venv/a.py",
                "p/__pycache__/a.pyc", ".env", "p/.env.local", "m.pkl", "m.joblib", "m.pt",
                "m.h5", "m.onnx", "logo.PNG", "key.pem", "CON.py", "a.py:stream"]
    entries = [(n, "x") for n in unwanted]
    entries += [("nested.zip", nested.getvalue()), ("big.csv", os.urandom(300 * 1024)),
                ("huge.py", os.urandom(3 * 1024 * 1024)), ("keep.py", "")]
    with ingest.ingest_zip(make_zip(tmp_path, entries)) as result:
        assert result.ok and result.kept == ["keep.py"]
        assert {s["path"] for s in result.skipped} == set(unwanted) | {"nested.zip", "big.csv", "huge.py"}
        assert all(s["reason"] for s in result.skipped)
        assert os.listdir(result.root) == ["keep.py"]


def test_conflicting_and_duplicate_names_do_not_overwrite(tmp_path):
    path = make_zip(tmp_path, [("a.py", "first"), ("A.py", "second"), ("a.py/b.py", "x")])
    with ingest.ingest_zip(path) as result:
        assert result.ok and result.kept == ["a.py"] and len(result.skipped) == 2
        assert open(os.path.join(result.root, "a.py")).read() == "first"


def test_temp_directory_is_removed_when_the_caller_fails(tmp_path):
    with pytest.raises(RuntimeError):
        with ingest.ingest_zip(make_zip(tmp_path, [("a.py", "")])) as result:
            root = result.root
            raise RuntimeError("caller bug")
    assert not os.path.exists(root)


def test_health_reports_ingestion(monkeypatch):
    assert "engine.codebase.ingest" in health.MODULES
    monkeypatch.setitem(health.MODULES, "engine.codebase.missing", "Broken Module")
    assert list(health.check_engines()) == ["Broken Module"]
