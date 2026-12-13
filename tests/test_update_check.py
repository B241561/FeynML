"""Update check: desktop only, opt-out, silent offline, fixed URL, daily cache."""

import json
import urllib.error

from engine import update_check as uc


def release(tag="v2.1.0", url="https://github.com/B241561/FeynML/releases/tag/v2.1.0", **kw):
    return lambda version: {"tag_name": tag, "html_url": url, **kw}


def boom(version):
    raise AssertionError("network must not be used")


def test_web_and_opt_out_never_fetch(tmp_path, monkeypatch):
    assert uc.check("2.0.0", str(tmp_path), desktop=False, fetch=boom) is None
    monkeypatch.setenv("FEYNML_NO_UPDATE_CHECK", "true")
    assert uc.check("2.0.0", str(tmp_path), desktop=True, fetch=boom) is None
    monkeypatch.delenv("FEYNML_NO_UPDATE_CHECK")
    (tmp_path / uc.OPT_OUT_FILE).write_text("")
    assert uc.check("2.0.0", str(tmp_path), desktop=True, fetch=boom) is None


def test_newer_release_found_and_cached(tmp_path):
    result = uc.check("2.0.0", str(tmp_path), True, now=1000, fetch=release())
    assert result == {"available": True, "latest": "2.1.0", "url": "https://github.com/B241561/FeynML/releases/tag/v2.1.0"}
    assert uc.check("2.0.0", str(tmp_path), True, now=1000 + 3600, fetch=boom)["available"]   # cached
    assert json.load(open(tmp_path / uc.STATE_FILE))["checked_at"] == 1000


def test_offline_is_silent(tmp_path):
    def offline(version):
        raise urllib.error.URLError("no network")
    assert uc.check("2.0.0", str(tmp_path), True, fetch=offline) is None
    assert uc.check("2.0.0", str(tmp_path), True, fetch=lambda v: "not a dict") is None


def test_untrusted_or_unusable_releases_are_ignored(tmp_path):
    for i, fetch in enumerate([release(url="https://evil.example/download"), release(tag="latest"),
                               release(prerelease=True), release(tag="v1.9.0")]):
        d = tmp_path / str(i)
        d.mkdir()
        assert uc.check("2.0.0", str(d), True, fetch=fetch)["available"] is False


def test_version_parsing():
    assert uc.parse_version("v2.10.0") > uc.parse_version("2.9.9")
    assert uc.parse_version("2.0") is None
