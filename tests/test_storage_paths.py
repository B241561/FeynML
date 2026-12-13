"""Storage path helper (engine/paths.py): dev vs frozen, and upload names."""

import os
import sys
from pathlib import Path

import pytest

from engine import paths

DIRS = (paths.get_uploads_dir, paths.get_reports_dir, paths.get_generated_reports_dir)


@pytest.fixture
def dev(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delenv("FEYNML_DESKTOP_MODE", raising=False)


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    bundle, home = tmp_path / "_MEI123", tmp_path / "home"
    bundle.mkdir()
    home.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home))
    return bundle, home


def test_dev_paths_stay_in_the_project(dev):
    root = Path(paths.__file__).parent.parent.resolve()
    assert Path(paths.get_database_path()) == root / "feynml.db"
    assert Path(paths.get_uploads_dir()) == root / "webapp" / "uploads"
    assert Path(paths.get_reports_dir()) == root / "webapp" / "reports"
    assert Path(paths.get_generated_reports_dir()) == root / "reports" / "generated"


def test_frozen_paths_are_per_user_and_never_in_the_bundle(frozen):
    bundle, home = frozen
    all_paths = [get() for get in DIRS] + [paths.get_database_path(), paths.get_log_file()]
    for path in map(Path, all_paths):
        assert home in path.parents
        assert bundle not in path.parents


def test_frozen_paths_survive_a_new_bundle_directory(frozen, monkeypatch, tmp_path):
    before = [get() for get in DIRS]
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_MEI999"))
    assert [get() for get in DIRS] == before


@pytest.mark.parametrize("folder", [paths.get_reports_dir, paths.get_generated_reports_dir])
def test_report_lookup_finds_both_writers(frozen, folder):
    target = os.path.join(folder(), "abc.json")
    Path(target).write_text("{}")
    assert paths.report_json_path("abc") == os.path.abspath(target)


def test_upload_names_are_unique_and_keep_the_extension():
    first, second = paths.unique_upload_name("loans.CSV"), paths.unique_upload_name("loans.CSV")
    assert first != second
    assert first.startswith("loans_") and first.endswith(".csv")


@pytest.mark.parametrize("name", ["数据.csv", "../../etc/passwd.csv", ".csv"])
def test_upload_names_are_safe(name):
    stored = paths.unique_upload_name(name)
    assert os.path.basename(stored) == stored
    assert not stored.startswith(".")
