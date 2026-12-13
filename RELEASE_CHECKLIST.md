# Release Checklist: FeynML v2.0.0

## Code
- [ ] `webapp/version.py` says `2.0.0`
- [ ] `pytest -q` passes with nothing deselected (0 failed, 0 collection errors)
- [ ] `python benchmark/run_benchmark.py`: dev split still 5/5 with 0 false positives; holdout numbers in `benchmark/README.md` and README match the output (re-score on a *new* holdout if rules changed)
- [ ] `python scripts/feynml-check benchmark/buggy_project` exits 1, `benchmark/fixed_project` exits 0
- [ ] All changes committed and pushed

## Windows build
- [ ] `pip install -r requirements-desktop.txt` in a fresh virtual environment (Python 3.12 or 3.11)
- [ ] `build.bat` finishes and `FeynML.spec` is still present afterwards
- [ ] Check `FeynML.spec` hidden imports for `statsmodels` and `networkx`; rebuild if analyses report them missing
- [ ] `tests/test_packaging.py` passes (every health-check module is in the spec)
- [ ] Optional installer: Inno Setup 6 installed, `build.bat installer` produces `dist\FeynML-Setup-2.0.0.exe`
- [ ] Signing (if a certificate is available): follow `docs/SIGNING.md`; `Get-AuthenticodeSignature` says `Valid`

## Clean Windows test (a machine or VM without Python)
- [ ] ZIP extracts and `FeynML.exe` starts
- [ ] SmartScreen path works ("More info" then "Run anyway")
- [ ] Footer shows `v2.0.0`; footer → diagnostics shows no failed engines or modules
- [ ] Installer: installs without admin, Start-menu entry works; uninstall keeps `%LOCALAPPDATA%\FeynML` and shows the message
- [ ] Code Investigator: upload a zip of `benchmark/buggy_project`, 5 findings shown; "Generate test" downloads a file
- [ ] Verify a fix: run the flow on a small project; confirm page shows command and patch; original folder unchanged afterwards
- [ ] Update check: with network a banner appears only if a newer GitHub release exists; offline nothing breaks
- [ ] Logs: `%LOCALAPPDATA%\FeynML\logs\app.log` rotates and contains no API keys or e-mail addresses

## Persistence test
- [ ] Sign up, upload a dataset and a model, run an analysis and a Leakage analysis
- [ ] Close the app, reopen it: account, datasets, reports and registry entries are still there
- [ ] Upload the same filename twice: both entries are kept
- [ ] Replace the EXE with a fresh copy: data is still there

## Render
- [ ] Dashboard Start Command and timeout checked
- [ ] Python version on Render is 3.11 or later
- [ ] `SECRET_KEY` set in the Render environment
- [ ] Deploy succeeds; sign up, upload and run an analysis on the live site
- [ ] Remember: on the free tier the filesystem is ephemeral, so data is lost on redeploy or restart (this includes `data/` scheduler jobs and Failure Memory)
- [ ] `/proof/verify` returns 404 on the live site (code execution is desktop-only)
- [ ] If schedules are wanted on the web: set `FEYNML_CRON_TOKEN` (16+ chars) and an external cron for `POST /models/cron/run-due`
- [ ] Groq: `GROQ_API_KEY` set if the AI reviewer/summaries should be available; investigations still work without it

## Publish
- [ ] Zip is named `FeynML_Portable.zip`
- [ ] Checksum: `Get-FileHash dist\FeynML_Portable.zip -Algorithm SHA256`
- [ ] GitHub Release `v2.0.0` created with `RELEASE_NOTES.md` and the checksum (tag must be `vX.Y.Z` and the release not a pre-release, or the update check ignores it)
- [ ] Installer `.exe` attached with its own SHA-256
- [ ] Download the published ZIP and confirm the checksum matches
