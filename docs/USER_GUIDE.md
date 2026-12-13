# FeynML user guide

FeynML investigates why a machine-learning model fails: in its data, in its
predictions, and (new in this release) in its code.

## Install

* **Windows installer:** run `FeynML-Setup-<version>.exe`. No admin rights needed;
  it installs to `%LOCALAPPDATA%\Programs\FeynML`.
* **Portable:** unzip `FeynML_Portable.zip` and run `FeynML.exe`.
* SmartScreen may warn about an unknown publisher: *More info → Run anyway*.

Your data (account, uploads, reports, logs) lives in `%LOCALAPPDATA%\FeynML`
and is **kept** when you uninstall or replace the EXE.

## 1. Investigate a dataset

1. **Upload** a CSV or JSON-lines file.
2. Pick the target column and, if you have them, the prediction, sensitive
   attribute and time columns.
3. FeynML runs drift, leakage, fairness, calibration, label-noise, missing-data,
   slice, temporal and root-cause checks and writes a report.

Try it with the demo: `python examples/generate_demo.py`, then upload
`examples/demo/loan_demo.csv` (see `examples/README.md` for what it should find).

## 2. Investigate code (Code Investigator)

Upload a zip of your project, or paste one file, plus a traceback or a sentence
about the problem. FeynML parses the code (it never runs or imports it) and
checks seven rules:

| Rule | What it finds |
|------|---------------|
| R1 | preprocessing fitted before the train/test split |
| R2 | `fit` on test or validation data |
| R3 | target column used as a feature |
| R4 | serving code that skips the training preprocessing |
| R5 | non-reproducible or time-ignoring split |
| R6 | unpinned or missing library versions |
| R7 | model saved without its fitted preprocessing |

* Tick **Also ask the AI reviewer** to send *redacted* snippets of the most
  relevant files to Groq. Every AI claim is checked against your code: wrong
  file, wrong line, or a quote that is not there → it is hidden under
  "could not be verified". "Insufficient evidence" is a normal answer.
* **Generate test** downloads a pytest file that fails while the bug is present
  and passes once it is fixed: `FEYNML_PROJECT_ROOT=<project> pytest test_feynml_r1_train_py.py`.
* Silence a finding on purpose with a comment on that line: `# feynml: ignore[R5]`.
* Measured accuracy (see `benchmark/README.md`): on a small held-out set,
  precision 0.71 and recall 0.63. It misses bugs that flow through helper
  functions in other files.

## 3. Verify a fix (desktop only)

*Code Investigator → Verify a fix*, or `/proof/verify`. Give your project folder,
the script that trains/evaluates, the metric name and a patch (`git diff`).
Your script must write the metric:

```python
import json, os
json.dump({"test_auc": auc}, open(os.environ["FEYNML_METRICS_FILE"], "w"))
```

FeynML shows the exact command and patch and asks you to confirm. It then runs
your script twice on an untouched copy and twice on a patched copy (your folder
is never changed; API keys are not passed to it) and reports **verified**,
**no change**, **worse**, **inconclusive** or **failed**. For leakage fixes a
*lower* score is expected: the old score was inflated.

## 4. Evidence graph and Failure Memory

*Evidence Graph* combines a saved investigation with your code findings. Links
only mean "these name the same feature or file", never "this caused that". The
summary is a template unless you allow AI; an AI summary that cites missing
evidence or invents a number is discarded.

*Save to Failure Memory* stores the case (only for your account). After you
**confirm** it, future investigations with the same signals show "Seen before"
and what fixed it.

## 5. Model registry and monitoring

*Model Registry*: register a model, add versions and move them through
development → staging → production → archived (one production version at a time).

* **Run now** compares a reference and a current dataset: PSI drift per feature,
  missing-value increases and accuracy drop. Results and alerts are saved.
* **Schedule** repeats it hourly/daily/weekly. The desktop app runs schedules
  itself; the web edition needs an external cron calling
  `POST /models/cron/run-due` with header `X-FeynML-Cron-Token` (set
  `FEYNML_CRON_TOKEN`, at least 16 characters).
* **Compare** two prediction columns on the same rows; if the 95% interval for
  the difference includes zero the answer is "no clear difference".

## 6. Command line / CI

```
python scripts/feynml-check path/to/project --format md|json|sarif --fail-on HIGH
```

Exit code 0 = clean, 1 = findings at or above `--fail-on`, 2 = usage error.
An example GitHub Actions workflow is in `docs/feynml-check.example.yml`.

## 7. Diagnostics, logs and updates

* Footer → **diagnostics** shows versions, which engines loaded and (desktop)
  the last log lines. Use *Copy for a bug report*.
* Logs rotate at 2 MB (5 files kept); keys, tokens, passwords and e-mail
  addresses are removed before writing.
* The desktop app checks GitHub once a day for a newer release and shows a
  banner. Nothing about you is sent. Turn it off with
  `FEYNML_NO_UPDATE_CHECK=true` or an empty file named `no_update_check` in the
  data folder.
