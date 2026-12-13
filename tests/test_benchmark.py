"""The benchmark runs end to end; the dev split must stay at 5/5 with no false positives."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_runner():
    spec = importlib.util.spec_from_file_location("run_benchmark", os.path.join(ROOT, "benchmark", "run_benchmark.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dev_split_regression():
    runner = load_runner()
    rows = [runner.score_project(n, b) for n, b in [
        ("buggy_project", __import__("json").load(open(os.path.join(ROOT, "benchmark", "ground_truth.json")))
         ["projects"]["buggy_project"]["bugs"]), ("fixed_project", []), ("clean_project", [])]]
    total = runner.summarise(rows)
    assert (total["tp"], total["fp"], total["fn"]) == (5, 0, 0)


def test_holdout_runs_and_reports_numbers():
    import json
    runner = load_runner()
    truth = json.load(open(os.path.join(ROOT, "benchmark", "ground_truth.json")))
    rows = [runner.score_project(n, s["bugs"]) for n, s in truth["projects"].items() if s["split"] == "holdout"]
    total = runner.summarise(rows)
    assert total["tp"] + total["fn"] == 8           # labelled holdout bugs
    assert 0 <= total["precision"] <= 1 and 0 <= total["recall"] <= 1
