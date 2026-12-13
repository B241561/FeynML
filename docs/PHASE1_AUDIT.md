# PHASE 1 AUDIT — FeynML Reliability Investigation

## Audit Method

All claims were verified by:
1. Reading source files (`engine/`, `webapp/services/analysis_runner.py`, `scripts/e2e_verification.py`)
2. Running `scripts/e2e_verification.py` (output captured in `e2e_output_v3.txt`)
3. Running `python -m pytest tests/ -q` (baseline test suite)
4. Crafting targeted reproduction scripts (scratch dir)

---

## Claims Verification Table

| ID | Claim | How I Tested | Result | Evidence |
|----|-------|-------------|--------|----------|
| C1 | Optional analysis modules raise `NoneType` errors when inputs are absent | Read `engine/integration/analysis_runner.py`; causal passed `None` treatment/outcome to `CausalInferenceEngine.run()` which calls `_resolve_target(df, None)` — that iterates common names, then raises ValueError | **CONFIRMED (PARTIAL)** | `causal_inference.py:492` calls `_resolve_target(df, None)` without None-guard; `engine/integration/analysis_runner.py:96-99` passes config values that may be None; webapp `analysis_runner.py` has None-guards |
| C2 | Label-noise hits Cleanlab error, falls back, flags ALL samples | Read `engine/label_noise.py:257-288`; ran e2e which logged exactly "Cleanlab error: pred_probs must have at least 6 columns... Falling back to confidence-based detection. Confidence-based detection identified 100 issues" | **CONFIRMED** | `e2e_output_v3.txt`; fallback logic at `label_noise.py:260-288` uses `mismatch OR low_confidence` with no implausibility guard |
| C3 | Causal fails when no treated/control rows | Ran e2e; causal logged "No treated or control observations" at `causal_inference.py:132` | **CONFIRMED** | `e2e_output_v3.txt`: "[ERROR] Causal inference failed: No treated or control observations"; `causal_inference.py:131-132` raises ValueError |
| C4 | e2e prints PASS even when modules failed/degraded | Read `scripts/e2e_verification.py:19`; PASS is determined by `result['status'] == 'ok'` (the outer envelope status), not by internal findings | **CONFIRMED** | `e2e_output_v3.txt`: final summary shows all 4 as PASS despite causal ERROR and label-noise flagging 100% of samples; `e2e_verification.py:19` |
| C5 | No capability detection before analysis | `webapp/services/analysis_runner.py` DOES call `CapabilityDetector` (lines 519-532), but the detection result is recorded only; it does not gate module execution. `engine/integration/analysis_runner.py` (used by e2e) has NO capability detection | **PARTIAL** | `webapp/services/analysis_runner.py:519-532`; `engine/integration/analysis_runner.py` has no capability check |
| C6 | Column mappings not validated before analysis | `webapp/services/analysis_runner.py:493` raises ValueError if target missing, but causal treatment/outcome columns are not validated before `CausalInferenceEngine.run()` in `engine/integration/analysis_runner.py` | **PARTIAL** | `engine/integration/analysis_runner.py:95-99`: no pre-flight column validation |
| C7 | Landing page/README inconsistent with implementation | NOT verified (out of scope for this step; documented per instructions) | **NOT REPRODUCED (not checked)** | Documentation-only claim; deferred per instructions |

---

## Bugs Found (Not in External Report)

### B1: e2e `_resolve_target` fallback causes wrong column selection
- **File**: `engine/base_module.py:231-261`
- **Symptom**: `_resolve_target(df, "movies")` infers `movie_rating` (a 5-class column) which Cleanlab cannot handle with default RF probabilities (5 classes < 6 required).
- **Impact**: Label noise always falls through to confidence-based fallback for any multi-class target.

### B2: Confidence-based fallback flags `mismatch | low_confidence` — always O(N) for random classifiers
- **File**: `engine/label_noise.py:265-267`
- **Symptom**: When RF prediction confidence < 0.5 (expected on noisy/small multi-class data), all samples flagged.
- **Impact**: 100% flagged reported as `CRITICAL` severity — misleading.

### B3: `DriftEngine` baseline is always implicit (first half of dataset)
- **File**: `webapp/services/analysis_runner.py:846-858`
- **Symptom**: `mid = len(df) // 2`; X_ref is first half, X_curr is second half — no label, no warning.
- **Impact**: Drift computed against undocumented baseline.

### B4: `test_explainability_engine.py` collection error crashes full test suite
- **File**: `tests/test_explainability_engine.py`
- **Symptom**: `python -m pytest tests/` exits code 1 with "ERROR tests/test_explainability_engine.py" during collection.
- **Impact**: CI would always fail; all subsequent tests skipped.

### B5: `engine/integration/analysis_runner.py` causal: `None` treatment passed to `_resolve_target`
- **File**: `engine/integration/analysis_runner.py:92`, `engine/causal_inference.py:492`
- **Symptom**: `_resolve_target(df, None)` falls through to common-name search, picks a wrong column, then fails with "No treated or control observations" (not a clear user error).
- **Impact**: Causal analysis fails cryptically; e2e reports PASS.

### B6: `LabelNoiseEngine._run()` (webapp path) uses `run()` not `_run()`
- **File**: `engine/modules/label_noise_engine.py:42`
- **Symptom**: `LabelNoiseEngine` defines `_run(y_proba, y_noisy)` but `BaseModule.run()` calls `_run(*args, **kwargs)`. Webapp calls `engine.run(y_proba, y_true)` — this works, but the engine has no implausibility guard.
- **Impact**: No guard on fraction > 0.5 flagged.

---

## Pipeline Map

```
entry point:
  webapp/services/analysis_runner.py → AnalysisRunner._execute()
    │
    ├── SchemaValidator.validate(df, target_col, pred_col)  [requires: df]
    ├── CapabilityDetector.detect(df, target_col, pred_col)  [requires: df]
    ├── DataQualityEngine.analyze(df, target_col)  [requires: df]
    ├── CalibrationEngine.evaluate(y_true, y_proba[:,1])  [requires: pred_col OR auto_predict]
    ├── FairnessEngine.run(y_true, y_preds, y_proba[:,1])  [requires: sensitive_col]
    ├── DriftEngine.run(X_curr)  [requires: df; baseline=implicit first-half]
    ├── SlicerEngine.run(y_true, y_pred, X, cols)  [requires: df, predictions]
    ├── LabelNoiseEngine.run(y_proba, y_true)  [requires: df, simulated/real proba]
    ├── LeakageEngine.run(X, y, df, model, cols, timestamp_col)  [requires: df]
    ├── MissingDataEngine.run(X_md, y)  [requires: df]
    ├── ExplainabilityEngine.run(model, X, cols)  [requires: uploaded_model]
    ├── ErrorTaxonomyEngine.run(y_true, y_pred, proba, X, cols, task)  [requires: df]
    ├── TemporalAnalysisEngine.run(y_true, y_preds, timestamps, proba)  [requires: timestamp_col]
    ├── ThresholdSimulatorEngine.run(y_true, proba)  [requires: classification + proba]
    ├── ModelComparisonEngine.run(model_reports=None)  [requires: none — always SKIPPED]
    ├── AutoRootCauseEngine.run(drift, slice, calib, dq, leakage, label_noise, fairness)  [requires: all above]
    ├── AIInvestigator.analyze(investigation, audience)  [requires: root_cause result]
    └── AudienceTranslator.translate(root_cause, ai_investigator, ...)  [requires: ai result]

secondary entry point (e2e / phase4 routes):
  engine/integration/analysis_runner.py → run_analysis()
    ├── label_noise  → engine.label_noise.LabelNoiseAnalyzer
    ├── leakage      → engine.leakage_detector.LeakageDetector
    ├── missing_data → engine.missing_data.MissingDataAnalyzer
    ├── causal       → engine.causal_inference.CausalInferenceEngine
    ├── explainability → engine.modules.explainability_engine.ExplainabilityEngine
    └── root_cause   → engine.modules.root_cause_engine.RootCauseEngine
```

---

## Baseline Test Suite Status (pre-fix)

```
tests/ (excluding test_explainability_engine.py — collection error):
  53 passed, 4 warnings

test_explainability_engine.py:
  ERROR during collection (import-time failure)
```

---

## Summary for Step 1+

Confirmed/Partial bugs to fix:
- **C2/B2**: Label-noise fallback implausibility guard (missing `> 50%` check → mark DEGRADED)
- **C3/B5**: Causal with no treated/control → SKIPPED (not FAILED), and pre-flight None guard
- **C4**: e2e harness truthfulness — PASS derived from actual statuses
- **B3**: Drift baseline documented explicitly in output
- **B4**: Fix `test_explainability_engine.py` collection error
- **C1**: None-safe guards for optional columns in `engine/integration/analysis_runner.py`

Not reproduced / deferred:
- **C7**: Docs inconsistency — not fixed in Phase 1 (per instructions)
