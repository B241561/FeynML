# Database migrations plan

FeynML creates tables with `db.create_all()` at start-up. `migrations/versions/`
is empty: there is no Alembic history yet.

## What `create_all` does and does not do

* It **creates missing tables**. Existing tables and their rows are untouched
  (tested in `tests/test_ops.py::test_create_all_keeps_existing_rows`).
* It **never alters an existing table**: a new column on an existing model is
  silently missing in old databases and the app fails at query time.

## Rule until Alembic is set up

New features store extra fields in **existing JSON columns** instead of new
columns:

| Feature | Where it is stored |
|---------|--------------------|
| Model version stage (`development/staging/production/archived`) and history | `model_versions.deployment_metadata["stage"]`, `["stage_history"]` |
| Model metadata (framework, team) | `monitored_models.model_metadata` |
| Batch monitoring results | `monitoring_runs.results["batch"]` + `alerts` rows |
| Scheduled jobs | `<data dir>/monitoring_jobs.json` |
| Failure Memory | `<data dir>/memory/user_<id>.json` |

## Moving to Alembic (when a real schema change is needed)

1. `pip install Flask-Migrate`, wire `Migrate(app, db)` in `webapp/app.py`.
2. On a copy of a real `feynml.db`: `flask db init` (once), then
   `flask db revision --autogenerate -m "baseline"` and **edit it to be empty**
   (the tables already exist), then `flask db stamp head` on existing installs.
3. Each later change: `flask db migrate -m "..."`, review the script, test
   upgrade **and** downgrade on a copy of a production database.
4. SQLite cannot `ALTER COLUMN`; use `with op.batch_alter_table(...)`.
5. Desktop: run `upgrade()` at start-up before `create_all`, after copying the
   database file to `feynml.db.bak-<version>`.
6. Promote JSON fields (e.g. `stage`) to real columns only with a data
   migration that copies the values, and keep reading the JSON for one release.
