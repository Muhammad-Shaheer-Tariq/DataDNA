# DataDNA

**ML-based automated dataset understanding, schema matching, and relationship discovery.**

BS Data Science final year project (ML + MLOps). Given multiple CSV or Excel files that name the same concepts differently and lack relationship documentation, DataDNA profiles each column, predicts its semantic type, matches equivalent (and flags partial) columns across datasets, discovers viable join keys with cardinality estimates, exports a versioned DataDNA JSON profile and relationship graph, and learns from human accept/reject feedback through a gated retraining loop.

See `CLAUDE.md` for the full architecture, API contract, ML design, and weekly plan.

## Folder Ownership

| Path | Owner | Notes |
|---|---|---|
| `frontend/` | Frontend owner | Streamlit UI; communicates with the backend only over HTTP + JSON. |
| `contracts/` | Shared (edit by backend owner) | API contract, mock responses, and sample CSVs. Changes require agreement from both partners. |
| `backend/`, `data/`, `models/`, `reports/`, `docs/`, `scripts/`, root configs | Backend owner | `datadna` Python package, FastAPI service, MLOps configs, tests, and documentation. |

`CLAUDE.md` is the single source of truth and is edited only by the backend owner.

## Backend Setup

Prerequisites: `git`, Python `3.11`, and [`uv`](https://docs.astral.sh/uv/).

Run all commands from the repository root (works on Linux, macOS, and Windows):

```bash
# 1. Create backend/.venv and install pinned dependencies (Python 3.11)
uv sync --project backend --extra dev --frozen --python 3.11

# 2. Optional: copy environment variable template (never commit .env)
cp .env.example .env

# 3. Install pre-commit hooks
uv run --project backend pre-commit install

# 4. Run developer tasks
uv run --project backend python scripts/tasks.py lint
uv run --project backend python scripts/tasks.py test
uv run --project backend python scripts/tasks.py mlflow-smoke
uv run --project backend python scripts/tasks.py mlflow-ui

# 5. Check DVC status (default local remote: ../datadna-dvc-storage)
uv run --project backend dvc status
```

To configure MLflow against a different tracking server or database, set `MLFLOW_TRACKING_URI` in `.env` or your shell. The default is `sqlite:///mlflow.db` in the repository root.

## Branch Workflow

- Feature branches: `feat/backend-*` and `feat/frontend-*` (use conventional commits).
- Open pull requests into `dev`.
- Merge `dev` into `main` at weekly milestones.
- Never commit data, models, `.env`, or secrets.

## Reproduce the MVP from a clean checkout

Use Python 3.11, uv and a trusted project-local SQLite MLflow registry. Run from the repository root.
The commands below target a POSIX shell. See [architecture](docs/architecture.md),
[data and licences](docs/data_sheet.md), [model cards](docs/model_cards/release-1.md),
[experiments](docs/experiments.md) and the [demo script](docs/demo.md).

For the measured CPU configuration, first follow the explicit model download in
[Step 7](CLAUDE.md#step-7-internal-features-and-optional-setup). The trained release embeds headers
only. The following commands use the same local environment for DVC subprocesses and the API.

```sh
uv sync --project backend --locked --extra dev --extra embeddings --python 3.11
export PATH="$PWD/backend/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python scripts/tasks.py minilm-smoke
dvc repro train
python -m datadna.evaluation.pipeline register
python -m uvicorn api.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

The first registration establishes champion aliases. Further registrations create challengers.
Use a clean workspace for a different configuration. For a lightweight run without MiniLM, replace
the first four commands and DVC training above with the following, then register and start as above.
Keep the no-embedding release separate from the measured CPU release.

```sh
uv sync --project backend --locked --extra dev --python 3.11
export PATH="$PWD/backend/.venv/bin:$PATH"
python -m datadna.synthetic.benchmark
python -m datadna.evaluation.pipeline train
```

In a second terminal, run the local HTTP demo. It uploads the three contract samples and writes
two explicitly simulated reviews. Do not expose the server publicly.

```sh
backend/.venv/bin/python scripts/demo.py
```

### Reproduce the frozen evaluation

Use the CPU environment above with the server stopped. Training never runs the frozen evaluation.
The following steps recreate the experiment in a fresh workspace. Never use the final test results
to select parameters. The Sakila command verifies the pinned archive and reads only the approved
key projections. It needs network access for the initial archive retrieval.

```sh
mkdir -p reports/mvp data/raw
sha256sum models/release/*.joblib > reports/mvp/freeze.sha256
dvc unfreeze evaluate
(trap 'dvc freeze evaluate' EXIT; dvc repro --single-item evaluate)
python scripts/diagnostics.py
python scripts/measure_local.py  # Linux peak RSS and service timing
curl -fLsS https://downloads.mysql.com/docs/sakila-db.zip -o data/raw/sakila-eval.zip
python scripts/sakila.py
python -m datadna.retraining.pipeline simulate
sha256sum --check reports/mvp/freeze.sha256
dvc status
```

The experiment writes per-task validation results under `models/release/`, aggregate results under
`reports/mvp/`, the registry in `mlflow.db` and artifacts in `mlruns/`. Run IDs and timing vary.
Keep model files and generated data ignored. DVC tracks their fingerprints locally. No external
DVC upload is required. Examine the run history with `python scripts/tasks.py mlflow-ui`.

For real, consented public-data reviews run `python -m datadna.retraining.pipeline reviewed` only
after reviewing provenance. The minimum is 20 compatible unambiguous suggestions with both classes.
Add `--drifted` after confirming a drift alert to lower the minimum to ten. Simulated votes are
excluded. The development benchmark is snapshotted on first use and the independent feedback
holdout remains synthetic. After an actual promotion, rollback uses
`python -m datadna.retraining.pipeline rollback --task matcher` or the same command with
`--task join_scorer`. Restart the API to refresh aliases. No previous alias exists before promotion.

### Checks and container handoff

```sh
uv run --project backend --locked --extra dev ruff check backend scripts
uv run --project backend --locked --extra dev pytest backend/tests
uv run --project backend --locked --extra dev python scripts/tasks.py features-smoke
git --no-pager diff --check
```

For the optional container demo, stop the host server, run `docker compose config --quiet` and
`docker compose up --build`. The container generates and trains its own lightweight synthetic
release on first start. Wait for Uvicorn startup, then run the HTTP demo from the host. Use
`docker compose down` when finished. Container-local runs, datasets and feedback are disposable.
Docker and the GitHub-hosted workflow still require independent verification.

### Streamlit handoff

This checkout has only a frontend placeholder. Once the partner supplies the documented app,
run from the repository root. Verify navigation, error states and the mock banner first. Stop
Streamlit before the real API run and keep the host API on port 8000.

```sh
uv run --python 3.11 --with-requirements frontend/requirements.txt --with pytest pytest frontend/tests
DATADNA_USE_MOCK=true DATADNA_MOCKS_DIR="$PWD/contracts/mocks" uv run --python 3.11 --with-requirements frontend/requirements.txt streamlit run frontend/app.py
DATADNA_USE_MOCK=false DATADNA_API_URL=http://127.0.0.1:8000 uv run --python 3.11 --with-requirements frontend/requirements.txt streamlit run frontend/app.py
```

Repeat the upload, profile, accept/reject, graph, download and monitoring flow. Week 1 frontend
verification remains open until this has been demonstrated.
