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
