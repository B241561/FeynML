# FeynML v2.0.0

## Features
- **Windows Desktop Edition:** portable app, no Python install needed, data kept in `%LOCALAPPDATA%\FeynML`.
- Failure investigation: drift, calibration, fairness, leakage, missing data, label noise and root cause.
- Model upload with feature mapping and SHAP explainability; LIME and SHAP agreement checks restored.
- Saved Reports now includes reports from the analysis pages.
- Uploading a file with an existing name no longer overwrites the earlier upload.

## How to run
1. Download `FeynML_Portable.zip` and check its SHA256 against the value below.
2. Extract it and double-click `FeynML.exe`.
3. If Windows SmartScreen appears, click **More info**, then **Run anyway** (the EXE is unsigned).

To run from source: `pip install -r requirements.txt`, then `python manage.py`.

## Known limitations
- Windows 10 or later only for the desktop edition; the EXE is unsigned.
- In the EXE, the Explainability analysis page and causal analysis may report missing modules.
- PDF export opens a printable page; analysis-page reports have no PDF or CSV export.
- Analysis-page reports created before this version are not listed under Saved Reports.
- AI summaries and the chatbot need an internet connection and your own API key.
- Only upload model files you trust: loading a `.pkl` or `.joblib` file can run code.

## SHA256
`<paste after building>`
