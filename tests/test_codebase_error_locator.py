"""Error locator: tracebacks from other machines, duplicate names, garbage input."""

import textwrap

from engine.codebase.error_locator import locate, match_path, parse_traceback
from engine.codebase.mapper import map_project

FILES = {
    "src/train.py": "import pandas as pd\nfrom src.features import build\n\ndef main():\n    X = build(pd.read_csv('d.csv'))\n",
    "src/features.py": "def build(df):\n    return df['income_band'].astype(float)\n",
    "src/serve/predict.py": "import joblib\nmodel = joblib.load('m.joblib')\n\ndef predict(row):\n    return model.predict([row])\n",
    "a/utils.py": "def helper():\n    return 1\n",
    "b/utils.py": "def helper():\n    return 2\n",
}

WINDOWS_TB = textwrap.dedent(r'''
    Traceback (most recent call last):
      File "C:\Users\dev\proj\src\train.py", line 5, in main
        X = build(pd.read_csv('d.csv'))
      File "C:\Users\dev\proj\src\features.py", line 2, in build
        return df['income_band'].astype(float)
      File "C:\Python311\Lib\site-packages\pandas\core\generic.py", line 6324, in astype
        new_data = self._mgr.astype(dtype=dtype, copy=copy, errors=errors)
    ValueError: could not convert string to float: 'high'
''')


def project(tmp_path):
    for name, code in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    return map_project(str(tmp_path), list(FILES))


def test_parse_splits_library_frames_and_reads_error():
    parsed = parse_traceback(WINDOWS_TB)
    assert [f["line"] for f in parsed["frames"]] == [5, 2]
    assert len(parsed["library_frames"]) == 1
    assert parsed["error_type"] == "ValueError"
    assert "could not convert" in parsed["message"]


def test_windows_paths_match_linux_zip_layout(tmp_path):
    ranked = locate(project(tmp_path), WINDOWS_TB)
    assert ranked["status"] == "ok"
    assert ranked["files"][0]["file"] == "src/features.py"   # innermost user frame first
    assert {"src/train.py", "src/features.py"} <= {f["file"] for f in ranked["files"]}
    assert not any("site-packages" in f["file"] for f in ranked["files"])


def test_linux_traceback_and_import_boost(tmp_path):
    tb = 'Traceback (most recent call last):\n  File "/home/u/proj/src/train.py", line 5, in main\nKeyError: \'x\'\n'
    ranked = locate(project(tmp_path), tb)
    by_file = {f["file"]: f for f in ranked["files"]}
    assert by_file["src/train.py"]["score"] >= 100
    assert any("imported by src/train.py" in r for r in by_file["src/features.py"]["reasons"])


def test_duplicate_basename_is_ambiguous_not_guessed(tmp_path):
    tb = 'Traceback (most recent call last):\n  File "/somewhere/else/utils.py", line 2, in helper\nValueError: bad\n'
    ranked = locate(project(tmp_path), tb)
    assert ranked["ambiguous"] and ranked["ambiguous"][0]["candidates"] == ["a/utils.py", "b/utils.py"]
    assert all(f["file"] not in ("a/utils.py", "b/utils.py") for f in ranked["files"])


def test_match_path_prefers_longest_suffix():
    files = ["a/utils.py", "b/utils.py", "pkg/a/utils.py"]
    assert match_path(files, r"D:\x\pkg\a\utils.py") == ("pkg/a/utils.py", [])
    assert match_path(files, "/nothing.py") == (None, [])


def test_plain_description_uses_roles(tmp_path):
    ranked = locate(project(tmp_path), "Predictions in production are wrong since the deploy")
    assert ranked["status"] == "ok"
    assert ranked["files"][0]["file"] == "src/serve/predict.py"


def test_garbage_and_empty_input_do_not_crash(tmp_path):
    proj = project(tmp_path)
    for text in ["", None, "\x00\x01 ###", 'File "x", line abc', "Traceback" * 1000]:
        ranked = locate(proj, text)
        assert ranked["status"] in ("ok", "no match")
    assert locate(proj, "")["status"] == "no match"


def test_error_symbol_boosts_file(tmp_path):
    ranked = locate(project(tmp_path), "KeyError: 'income_band'")
    assert ranked["files"][0]["file"] == "src/features.py"
