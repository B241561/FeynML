"""Demo kit reproducibility and the engine bugs it exposed."""

import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_demo", os.path.join(ROOT, "examples", "generate_demo.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_is_reproducible():
    gen = _generator()
    first, _, planted = gen.build()
    second, _, _ = gen.build()
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == gen.N_ROWS
    assert len(planted["flipped_rows"]) == int(gen.N_ROWS * gen.LABEL_NOISE_RATE)


def test_leakage_without_a_model_finds_the_planted_column():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scratch", "phase4", "feature_leakage"))
    from target_leakage import leakage_score

    df, _, _ = _generator().build()
    features = ["age", "income", "credit_score", "debt_to_income", "collections_flag"]
    scores = leakage_score(df[features], df["defaulted"].values, None, features)
    assert scores["collections_flag"] > 0.85
    assert max(v for k, v in scores.items() if k != "collections_flag") < 0.85


def test_fairness_flags_bias_against_either_group():
    from engine.modules.fairness_engine import FairnessEngine

    rng = np.random.default_rng(0)
    groups = np.array(["A", "B"] * 200)
    y_true = rng.integers(0, 2, 400)
    y_pred = np.where(groups == "B", 1, rng.integers(0, 2, 400))  # B favoured: DI > 1
    engine = FairnessEngine()
    engine.register_axis("group", groups.tolist())
    report = engine.run(y_true.tolist(), y_pred.tolist())
    assert report["severity"] not in ("NONE", "LOW")


def test_temporal_trend_runs():
    from engine.modules.temporal_analysis_engine import TemporalAnalysisEngine

    engine = TemporalAnalysisEngine(verbose=False)
    trends = engine._analyze_trends([{"accuracy": a} for a in (0.9, 0.8, 0.7, 0.6)], "classification")
    assert isinstance(trends, dict)
