# Claims and evidence

This page lists what FeynML claims, and how each claim is backed. It was moved out of the main README so the README can stay readable.

"Tested" means an
automated test in `tests/` checks it.

| Claim | Evidence | Status |
|-------|----------|--------|
| Uploaded code is never executed or imported by the Code Investigator | AST only; zip-slip/bomb/symlink defences (`tests/test_codebase_ingest.py`); source not persisted (`tests/test_codebase_web.py::test_source_is_not_persisted`) | Tested |
| AI review claims are checked against the code | File, line (±3) and quoted evidence must match, or the claim is hidden; fake files, wrong lines and prompt injection covered (`tests/test_codebase_investigator.py`) | Tested with a mocked LLM; **not tested against live Groq** |
| Secrets are redacted before anything goes to the LLM | `tests/test_codebase_investigator.py::test_prompt_is_redacted_and_delimited`, `test_redact_patterns` | Tested (pattern-based: an unusual secret format can slip through) |
| Rule accuracy | Hand-labelled benchmark, holdout written after the rules were frozen (`benchmark/`) | **Holdout precision 0.71, recall 0.63** on 8 bugs in 4 small projects. Dev split 1.00/1.00 (written with the rules, not a fair estimate) |
| Generated tests fail on the bug and pass on the fix | `tests/test_proof_generator.py` on the benchmark buggy/fixed projects | Tested for R1–R7 |
| Fix verification only runs after explicit confirmation | Single-use tokens bound to the exact command + patch, Origin check, env allowlist, timeout kills the process tree (`tests/test_proof_runner.py`, `tests/test_proof_web.py`) | Tested on Linux; **Windows process-tree kill (`taskkill /T`) not run** |
| Evidence-graph links are exact name matches, never causal claims | `tests/test_evidence.py` | Tested |
| AI summaries cannot invent numbers or citations | Citation and number checks with template fallback (`tests/test_evidence.py`) | Tested with a mocked LLM |
| Users only see their own models, runs, datasets, reports, memory | `tests/test_ops.py::test_users_are_isolated`, `tests/test_web_security.py`, `tests/test_web_hardening.py`, `tests/test_evidence.py` | Tested |
| Upgrading keeps existing data | `create_all` keeps old rows (`tests/test_ops.py::test_create_all_keeps_existing_rows`); new fields use existing JSON columns, see `docs/MIGRATIONS.md` | Tested |
| Demo dataset problems are detected | `examples/README.md` table, `tests/test_demo_and_engine_fixes.py` | Tested; label noise is **over-flagged** (170 rows vs 28 planted) |
| Desktop EXE and installer work | `FeynML.spec`, `build.bat`, `installer/FeynML.iss`; every health-check module is in the spec (`tests/test_packaging.py`) | **EXE and installer have not been built or run for v2.0.0** |
| License | MIT, see the `LICENSE` file in the repository root | n/a |

These statuses were written for the v2.0.0 release. If you change the code, re-check the matching test.
