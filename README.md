# FeynML: ML Failure Investigation

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)
![Flask](https://img.shields.io/badge/flask-3-green.svg)
![Version](https://img.shields.io/badge/version-2.0.0-informational.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

**Understanding why models fail.**

FeynML explains **why** a machine-learning model fails. It checks the data
(drift, leakage, fairness, calibration, label noise, missing values, weak
slices), checks the code (static rules for common ML bugs) and connects the two,
with every claim tied to evidence you can inspect.

It runs as a Flask web app (local or hosted) and as a Windows desktop app. The
desktop edition can also *run* your training script to check whether a fix
actually changes the metric.

**Live demo:** [feynml-1.onrender.com](https://feynml-1.onrender.com) (free hosting, so the first load can be slow
and data is cleared when the server restarts). Model upload and fix verification
run code, so they are available only in the Desktop Edition.

The name comes from Richard Feynman's idea that you only understand something
when you can explain it: FeynML tries to explain a failure, not just report it.

---

## 🎯 Problem statement

Models in production degrade through data drift, broken pipelines and plain
bugs. Monitoring tools tell you **that** a metric dropped, but rarely **why**.
FeynML goes after the why:

- **Find the cause, not just the alarm.** Rank the features and patterns behind a drop.
- **Check the code as well as the data.** Many "model problems" are preprocessing bugs.
- **Keep claims checkable.** Every finding points at a column, a file and line, or a metric you can verify.
- **Explain it to the right reader.** Nine audience types, from ML engineer to loan officer.

---

## ✨ What FeynML does

### 🔍 Dataset investigation
- **Drift:** KS test, PSI and a domain classifier, with ID columns excluded automatically
- **Target leakage** and **label noise** detection
- **Missing data:** mechanism analysis (MCAR / MAR / MNAR)
- **Fairness:** demographic parity and disparate impact across groups
- **Calibration:** reliability diagram, ECE and Brier score
- **Slice finder, temporal trends and a threshold simulator**
- **Root-cause ranking** that scores features by evidence, with the score breakdown shown

### 🧑‍💻 Code Investigator (`/codebase/`)
- Upload a project **zip** (or paste code) plus an optional error or problem description
- **7 static rules (R1–R7)** over `.py` and `.ipynb`, found with AST only: uploaded code is **never run or imported**
- A traceback maps to the relevant files; ambiguous matches are reported as ambiguous, not guessed
- Optional **AI review** whose claims are verified against the code (file, line and quoted evidence must match)

### 🧪 Proof
- A generated `pytest` file for each finding, which fails on the bug and passes on the fix
- **Desktop only:** "verify a fix" runs your script before and after a patch, after explicit confirmation

### 🕸 Evidence graph (`/evidence/`)
- Dataset findings and code findings linked **only** by exact feature or file names (a link is not a causal claim)
- A checked summary: citations and numbers are validated, with a template fallback
- **Failure Memory** of earlier confirmed cases

### 📈 Monitoring (`/models/`)
- Model registry with stages, batch drift, quality and accuracy checks with alerts
- Scheduled checks, and a two-model prediction comparison

### 🌐 Reports for different readers
- Nine audience types: ML engineer, executive, doctor, loan officer, student, HR manager, insurance analyst, legal / compliance officer, researcher
- Export as JSON and CSV; PDF export needs the optional `xhtml2pdf` package

### 🛠 CLI and operations
- `feynml-check` with Markdown, JSON and SARIF output and CI exit codes
- Rotating redacted logs, a `/diagnostics` page, a startup health check, and a Windows installer script

---

## 🏗 Architecture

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

`*` The runner and verifier exist only in the desktop edition; the web server never imports them (tested).

<img width="1024" height="572" alt="FeynML architecture" src="https://github.com/user-attachments/assets/7cd54f08-b036-4fb1-8549-db6f853ab1d2" />

---

## 📊 Demo: what a run finds

`python examples/generate_demo.py` writes a synthetic loan dataset with planted
problems (fixed seed, identical every run). Upload `examples/demo/loan_demo.csv`
with target `defaulted`, prediction `prediction`, sensitive `group`, time
`application_date`:

| Planted problem | Result |
|-----------------|--------|
| Drift in income and credit score | **Caught:** `income` (PSI 3.56), `credit_score` (PSI 2.76), CRITICAL |
| `collections_flag` recorded after the outcome | **Caught:** leakage score 0.94, ranked first root cause |
| +0.30 score bias for group B | **Caught:** parity gap 0.21, MEDIUM |
| 8% label flips (28 rows) | **Partly:** flags 170 rows; 68% of planted flips are among the 100 listed |
| Calibration side effect | **Caught:** ECE 0.13, HIGH |
| No missing data | Correctly reports none |

The misses are listed on purpose. A two-minute scripted walkthrough is in
[`DEMO_SCRIPT.md`](DEMO_SCRIPT.md).

### Code Investigator accuracy

Measured on a hand-labelled benchmark ([`benchmark/`](benchmark/README.md)). The
holdout projects were written **after** the rules were frozen:

| Split | Precision | Recall |
|-------|-----------|--------|
| Holdout (8 bugs, 4 small projects) | **0.71** | **0.63** |
| Dev (written together with the rules) | 1.00 | 1.00 (not a fair estimate) |

Recall drops when a bug is spread across helper functions or several files.

---

## 🎬 Walkthrough and screenshots

[![FeynML Workflow](https://img.youtube.com/vi/0jthubG-RxY/maxresdefault.jpg)](https://youtu.be/0jthubG-RxY)

> Click the thumbnail to watch the FeynML walkthrough on YouTube.

### Landing page
<img width="1913" height="973" alt="Landing page" src="https://github.com/user-attachments/assets/aca021b4-34ad-47d4-94e8-7c46ba28cc0c" />

### Dataset upload and setup
Upload a CSV or JSON dataset, then pick the target, prediction and analysis options.

<img width="1917" height="978" alt="Dataset upload" src="https://github.com/user-attachments/assets/0e1fb289-62ef-4cd9-b93f-ab81af895b5b" />

<img width="1915" height="1027" alt="Investigation setup" src="https://github.com/user-attachments/assets/6a710f8a-0112-46ee-8e49-94eea49231ed" />

### Investigation dashboard
Model health, risk indicators, drift, fairness, calibration and diagnostic insights.

<img width="1918" height="920" alt="Investigation dashboard" src="https://github.com/user-attachments/assets/a099330c-1ffa-4c70-ba21-7cded8445ff3" />

### AI investigation report
Generated executive summary and detailed root cause analysis.

<img width="1918" height="925" alt="AI investigation report" src="https://github.com/user-attachments/assets/27b855c4-f1f3-4e85-a5c8-ec19bd225bb8" />

<img width="1918" height="922" alt="AI investigation report, details" src="https://github.com/user-attachments/assets/15792a86-3a24-4acc-8f07-ef72287abab1" />

### Visual explorer
Interactive Plotly charts for deeper investigation.

<img width="1918" height="913" alt="Visual explorer" src="https://github.com/user-attachments/assets/67264492-fc43-405c-ae47-39ff9ffb789d" />

<img width="1918" height="920" alt="Visual explorer, more charts" src="https://github.com/user-attachments/assets/7a6dec40-af93-42e0-a7f7-e26095ee69b9" />

<!-- TODO: add screenshots of /codebase/, /evidence/ and /models/ here (drag the image into the GitHub editor to get a URL). -->

---

## 🔎 Code Investigator rules

| Rule | Finds | Known limit |
|------|-------|-------------|
| R1 | Preprocessing fitted before the train/test split | Follows data within one file only |
| R2 | `fit` on test/validation data | Relies on names containing test/val |
| R3 | Target column used as a feature | Target must be selected with a literal column name |
| R4 | Serving code predicts without the training preprocessing | Cannot tell that a loaded object is a Pipeline (false positive on the clean holdout) |
| R5 | Split without `random_state`, or random split of time-sorted data | Only `train_test_split` |
| R6 | Unpinned or missing requirements | Only `requirements*.txt` |
| R7 | Model saved without its fitted preprocessing | Only objects saved in the same file as the fit |

Suppress a finding on purpose with `# feynml: ignore[R5]` on the flagged line.

---

## 🚀 Quick start

```bash
git clone https://github.com/B241561/FeynML.git
cd FeynML
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py                                       # http://localhost:5000
```

Sign up on the first page, then open **Start New Investigation** and upload a CSV.

Optional environment variables:

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Flask session key. **Set it in any shared deployment.** |
| `GROQ_API_KEY`, `GROQ_MODEL` | Enables the chatbot, AI code review and AI evidence summaries (default model `openai/gpt-oss-120b`). Everything else works without it. |
| `FEYNML_DEBUG=true` | Flask debug mode (off by default). |
| `FEYNML_DESKTOP_MODE=true` | Desktop behaviour outside the EXE (model upload, fix verification, local scheduler). **Never set this on a public server.** |
| `FEYNML_CRON_TOKEN` | Enables `POST /models/cron/run-due` for scheduled checks on the web edition (16+ characters). |
| `FEYNML_NO_UPDATE_CHECK=true` | Disables the desktop update check. |
| `FEYNML_DATA_DIR` | Folder for scheduler jobs and Failure Memory (default `./data`, desktop `%LOCALAPPDATA%\FeynML`). |

Run the tests and the benchmark:

```bash
python -m pytest -q
python benchmark/run_benchmark.py
python scripts/feynml-check benchmark/buggy_project      # exit code 1: findings
```

---

## 🪟 Desktop edition (Windows)

- **Portable:** unzip `FeynML_Portable.zip` and run `FeynML.exe`.
- **Installer:** `build.bat installer` (needs Inno Setup 6) produces `dist\FeynML-Setup-<version>.exe`: per-user, no admin rights.
- Data lives in `%LOCALAPPDATA%\FeynML` (database, uploads, reports, logs, Failure Memory, scheduler jobs) and is kept on uninstall or EXE replacement.
- The EXE is **not code-signed**, so Windows SmartScreen warns (More info → Run anyway). See [`docs/SIGNING.md`](docs/SIGNING.md).
- Desktop only: model upload (unpickling runs code, so use only your own files), fix verification, the background scheduler, and the daily update check (it calls the GitHub releases API only; nothing about you is sent).

Build from source: `pip install -r requirements-desktop.txt`, then `build.bat` (it runs the tests first). Full steps: [`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md).

---

## ⚠️ Status and known limitations

FeynML v2.0.0 is a working portfolio-grade project, not a hardened product. The
limits below are real:

- Rule recall is modest (0.63 on the holdout) and drops for logic spread across helper functions and modules.
- The label-noise engine over-flags on biased prediction columns.
- The AI reviewer and AI summaries were tested with a mocked LLM; not yet against live Groq.
- No CSRF tokens on forms. The code-execution endpoints check the request Origin instead.
- On Render's free tier the disk is ephemeral: database, uploads, scheduler jobs and Failure Memory are lost on restart.
- Rate limits are kept in process memory and apply per server process.
- The EXE and installer have not been verified on a clean Windows machine for this release.

Every claim, the test that backs it and its status are listed in
[`docs/EVIDENCE.md`](docs/EVIDENCE.md).

---

## 🗺 Roadmap

Plans, not promises.

**Next**
- [ ] Verify the EXE and installer on a clean Windows machine, then publish the release
- [ ] Test the AI review and summaries against the live Groq API
- [ ] CSRF protection for forms
- [ ] Better rule recall across helper functions and files
- [ ] Calibrate the label-noise engine on biased prediction columns

**Later**
- [ ] Code-signed Windows builds
- [ ] Persistent hosted database
- [ ] Integrations with MLOps platforms
- [ ] Enterprise SSO and role-based access control

---

## 📚 Documentation

| Document | For |
|----------|-----|
| [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) | Using every feature |
| [`examples/README.md`](examples/README.md), [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) | The demo dataset and a scripted walkthrough |
| [`benchmark/README.md`](benchmark/README.md) | How rule accuracy was measured |
| [`docs/EVIDENCE.md`](docs/EVIDENCE.md) | Claims and the tests behind them |
| [`docs/MIGRATIONS.md`](docs/MIGRATIONS.md) | Database change policy |
| [`docs/SIGNING.md`](docs/SIGNING.md) | Code signing the Windows builds |
| [`docs/feynml-check.example.yml`](docs/feynml-check.example.yml) | CI workflow for your own ML project |
| [`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md), [`RELEASE_NOTES.md`](RELEASE_NOTES.md) | Shipping a release |

## 📁 Repository layout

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

---

## 🛠 Tech stack

- **Backend:** Python, Flask, SQLAlchemy, pandas, NumPy, SciPy, scikit-learn, statsmodels, SHAP
- **Frontend:** Jinja2 templates, Bootstrap, Plotly, custom CSS design system
- **LLM (optional):** Groq API
- **Desktop:** PyInstaller, embedded WebView, Inno Setup installer

## 🤝 Contributing

Contributions are welcome. Open an issue first for larger changes.

1. Fork the repository
2. Create a branch (`git checkout -b feature/short-name`)
3. Run `python -m pytest -q` before you commit
4. Open a Pull Request

## 📄 License

Released under the [MIT License](LICENSE).

## 👤 Author

Created by **Arman Kaushik** ([@B241561](https://github.com/B241561)).

## 🙏 Acknowledgments

- Statistical methods follow standard practice in ML monitoring (KS test, PSI, ECE)
- Visualization by Plotly; web framework by Flask
