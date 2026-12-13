# FeynML: ML Failure Investigation

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)
![Flask](https://img.shields.io/badge/flask-3-green.svg)
![Version](https://img.shields.io/badge/version-2.0.0-informational.svg)

FeynML explains **why** a machine-learning model fails. It checks the data
(drift, leakage, fairness, calibration, label noise, missing values, weak
slices), the code (static rules for common ML bugs) and connects the two, with
every claim tied to evidence you can inspect.

It runs as a Flask web app (local or Render) and as a Windows desktop app.
The desktop edition can also *run* your training script to check whether a fix
actually changes the metric.

---

## What it does

| Area | What you get | Where |
|------|--------------|-------|
| Dataset investigation | Drift (KS, PSI, domain classifier), target leakage, fairness (parity, disparate impact), calibration (ECE, Brier), label noise, missing-data mechanisms, slice finder, temporal trends, threshold simulation, root-cause ranking, audience-specific write-ups | Upload → Configure → Report |
| Code Investigator | 7 static rules (R1–R7) over `.py` and `.ipynb` in a zip or pasted file; traceback → relevant files; optional AI review whose claims are verified against the code | `/codebase/` |
| Proof | Generated pytest file per finding; desktop-only "verify a fix" that runs your script before/after a patch | `/codebase/` → Generate test, `/proof/verify` |
| Evidence graph | Dataset findings + code findings linked only by exact feature/file names; checked summary; Failure Memory of past cases | `/evidence/` |
| Monitoring | Model registry with stages, batch drift/quality/accuracy checks with alerts, scheduled checks, two-model prediction comparison | `/models/` |
| CLI / CI | `feynml-check` with Markdown, JSON and SARIF output and CI exit codes | `scripts/feynml-check` |
| Operations | Rotating redacted logs, `/diagnostics`, startup health check, desktop update check, Windows installer script | footer → diagnostics |

## How it fits together

```mermaid
flowchart LR
    subgraph Inputs
        D[Dataset CSV/JSONL]
        C[Project zip / pasted code]
        T[Traceback or description]
    end
    subgraph Engines["engine/"]
        M[modules/*_engine.py<br/>drift, leakage, fairness,<br/>calibration, label noise, ...]
        RC[Root cause ranking]
        CB[codebase/<br/>ingest → mapper → rules<br/>error_locator → investigator]
        EV[evidence/<br/>graph builder + checked report]
        MON[monitoring/<br/>registry, batch, compare, scheduler]
        PR[proof/<br/>test generator<br/>runner + verifier*]
    end
    D --> M --> RC --> R[(Report JSON)]
    C --> CB
    T --> CB
    CB -->|rule + verified AI findings| UI[Flask pages]
    R --> EV
    CB --> EV
    EV --> MEM[(Failure Memory<br/>per-user JSON)]
    R --> UI
    D --> MON --> DB[(SQLite: runs, alerts)]
    CB --> PR
    G[Groq LLM, optional] -.redacted snippets / evidence list.-> CB
    G -.-> EV
```

`*` The runner and verifier exist only in the desktop edition; the web server
never imports them (tested).

## Claims and evidence

What this README claims, and how each claim is backed. "Tested" means an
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
| License | README previously said MIT | **No LICENSE file in the repository**: the owner needs to add one |

## Demo: what a run finds

`python examples/generate_demo.py` writes a synthetic loan dataset with
planted problems (fixed seed, identical every run). Upload
`examples/demo/loan_demo.csv` with target `defaulted`, prediction
`prediction`, sensitive `group`, time `application_date`:

| Planted | Result |
|---------|--------|
| Drift in income and credit score | Caught: `income` (PSI 3.56), `credit_score` (PSI 2.76), CRITICAL |
| `collections_flag` recorded after the outcome | Caught: leakage score 0.94, ranked first root cause |
| +0.30 score bias for group B | Caught: parity gap 0.21, MEDIUM |
| 8% label flips (28 rows) | Partly: flags 170 rows; 68% of planted flips are among the 100 listed |
| Calibration side-effect | Caught: ECE 0.13, HIGH |
| No missing data | Correctly reports none |

A two-minute walkthrough is in `DEMO_SCRIPT.md`.

## Walkthrough and screenshots

Watch the full FeynML walkthrough:

[![FeynML Workflow](https://img.youtube.com/vi/0jthubG-RxY/maxresdefault.jpg)](https://youtu.be/0jthubG-RxY)

> Click the thumbnail to watch the FeynML walkthrough on YouTube.

### Architecture

<img width="1024" height="572" alt="FeynML architecture" src="https://github.com/user-attachments/assets/7cd54f08-b036-4fb1-8549-db6f853ab1d2" />

### Landing page

The public landing page introducing FeynML and its investigation workflow.

<img width="1913" height="973" alt="Landing page" src="https://github.com/user-attachments/assets/aca021b4-34ad-47d4-94e8-7c46ba28cc0c" />

### Dataset upload

Upload a CSV or JSON dataset to begin a new investigation.

<img width="1917" height="978" alt="Dataset upload" src="https://github.com/user-attachments/assets/0e1fb289-62ef-4cd9-b93f-ab81af895b5b" />

Configure the investigation by selecting target columns and analysis options.

<img width="1915" height="1027" alt="Investigation setup" src="https://github.com/user-attachments/assets/6a710f8a-0112-46ee-8e49-94eea49231ed" />

### Investigation dashboard

Model health, risk indicators, drift analysis, fairness metrics, calibration quality and diagnostic insights.

<img width="1918" height="920" alt="Investigation dashboard" src="https://github.com/user-attachments/assets/a099330c-1ffa-4c70-ba21-7cded8445ff3" />

### AI investigation report

Generated executive summary and detailed root cause analysis.

<img width="1918" height="925" alt="AI investigation report" src="https://github.com/user-attachments/assets/27b855c4-f1f3-4e85-a5c8-ec19bd225bb8" />

<img width="1918" height="922" alt="AI investigation report, details" src="https://github.com/user-attachments/assets/15792a86-3a24-4acc-8f07-ef72287abab1" />

### Visual explorer

Interactive Plotly charts for deeper investigation.

<img width="1918" height="913" alt="Visual explorer" src="https://github.com/user-attachments/assets/67264492-fc43-405c-ae47-39ff9ffb789d" />

<img width="1918" height="920" alt="Visual explorer, more charts" src="https://github.com/user-attachments/assets/7a6dec40-af93-42e0-a7f7-e26095ee69b9" />

## Code Investigator rules

| Rule | Finds | Known limit |
|------|-------|-------------|
| R1 | Preprocessing fitted before the train/test split | Follows data within one file only |
| R2 | `fit` on test/validation data | Relies on names containing test/val |
| R3 | Target column used as a feature | Target must be selected with a literal column name |
| R4 | Serving code predicts without the training preprocessing | Cannot tell a loaded object is a Pipeline (false positive on the clean holdout) |
| R5 | Split without `random_state`, or random split of time-sorted data | Only `train_test_split` |
| R6 | Unpinned or missing requirements | Only `requirements*.txt` |
| R7 | Model saved without its fitted preprocessing | Only objects saved in the same file as the fit |

Suppress a finding on purpose with `# feynml: ignore[R5]` on the flagged line.

## Quick start

```bash
git clone https://github.com/B241561/FeynML.git
cd FeynML
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py                                       # http://localhost:5000
```

Optional environment variables:

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Flask session key. **Set it in any shared deployment.** |
| `GROQ_API_KEY`, `GROQ_MODEL` | Enables the chatbot, AI code review and AI evidence summaries (default model `openai/gpt-oss-120b`). Everything else works without it. |
| `FEYNML_DEBUG=true` | Flask debug mode (off by default). |
| `FEYNML_DESKTOP_MODE=true` | Desktop behaviour outside the EXE (model upload, fix verification, local scheduler). |
| `FEYNML_CRON_TOKEN` | Enables `POST /models/cron/run-due` for scheduled checks on the web edition (16+ characters). |
| `FEYNML_NO_UPDATE_CHECK=true` | Disables the desktop update check. |
| `FEYNML_DATA_DIR` | Folder for scheduler jobs and Failure Memory (default `./data`, desktop `%LOCALAPPDATA%\FeynML`). |

Run the tests and the benchmark:

```bash
python -m pytest -q
python benchmark/run_benchmark.py
python scripts/feynml-check benchmark/buggy_project      # exit code 1: findings
```

## Desktop edition (Windows)

* **Portable:** unzip `FeynML_Portable.zip`, run `FeynML.exe`.
* **Installer:** `build.bat installer` (needs Inno Setup 6) produces
  `dist\FeynML-Setup-<version>.exe`: per-user, no admin rights.
* Data lives in `%LOCALAPPDATA%\FeynML` (database, uploads, reports, logs,
  Failure Memory, scheduler jobs) and is kept on uninstall or EXE replacement.
* The EXE is **not code-signed**, so SmartScreen warns ("More info → Run anyway").
  See `docs/SIGNING.md`.
* Desktop-only: model upload (unpickling runs code, so only your own files),
  fix verification, the background scheduler, and the daily update check
  (GitHub releases API only; nothing about you is sent).

Build from source: `pip install -r requirements-desktop.txt`, then `build.bat`
(runs the tests first). Full steps: `RELEASE_CHECKLIST.md`.

## Known limitations

* Rule recall is modest (0.63 on the holdout) and drops for logic spread across helper functions and modules.
* The label-noise engine over-flags on biased prediction columns.
* The AI reviewer and AI summaries have only been tested with a mocked LLM in this release.
* No CSRF tokens on forms. The code-execution endpoints check the request Origin instead.
* The web edition on Render's free tier has an ephemeral disk: database, uploads, scheduler jobs and Failure Memory are lost on restart.
* Rate limits (chatbot, code investigations, cron trigger) are kept in process memory and apply per server process.
* The EXE and the installer were not built or tested on a clean Windows machine for this release.

## Documentation

| Document | For |
|----------|-----|
| `docs/USER_GUIDE.md` | Using every feature |
| `examples/README.md`, `DEMO_SCRIPT.md` | The demo dataset and a scripted walkthrough |
| `benchmark/README.md` | How rule accuracy was measured |
| `docs/MIGRATIONS.md` | Database change policy |
| `docs/SIGNING.md` | Code signing the Windows builds |
| `docs/feynml-check.example.yml` | CI workflow for your own ML project |
| `RELEASE_CHECKLIST.md`, `RELEASE_NOTES.md` | Shipping a release |

## Repository layout

```text
engine/
  modules/          dataset engines (drift, leakage, fairness, calibration, ...)
  codebase/         ingest, mapper, rules, error_locator, investigator, pipeline, cli
  proof/            test_generator, runner*, verifier*        (* desktop only)
  evidence/         graph models, builder, checked report
  monitoring/       registry stages, batch checks, comparison, scheduler
  llm/              shared Groq client with timeout
  memory.py, update_check.py, logging_setup.py, health.py, paths.py
webapp/             Flask app, routes/, services/, templates/
scratch/            statistical implementations loaded by the engines
benchmark/          labelled projects + run_benchmark.py
examples/           demo dataset generator
installer/          Inno Setup script
tests/              pytest suite
```
