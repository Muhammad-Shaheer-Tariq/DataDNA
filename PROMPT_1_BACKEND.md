Read AGENTS.md and then all of CLAUDE.md before doing anything.

TASK: Step 1, create the repository skeleton. I am the backend owner. The current folder is the repo root
(do not create another `datadna/` folder inside it).

Create exactly this structure:

datadna/
├── AGENTS.md
├── CLAUDE.md
├── README.md
├── .gitignore
├── .dockerignore
├── .env.example
├── .pre-commit-config.yaml
├── docker-compose.yml
├── dvc.yaml
├── params.yaml
├── .github/
│   ├── pull_request_template.md
│   └── workflows/ci.yml
├── contracts/                      (shared API contract)
│   ├── README.md
│   ├── mocks/                      health, model_info, datasets, profile, match,
│   │                               joins, dna, feedback, feedback_summary, drift (.json)
│   └── sample_data/                customers_a.csv, customers_b.csv, customers_c.csv
├── backend/                        (backend owner)
│   ├── pyproject.toml
│   ├── Dockerfile
│   ├── src/datadna/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── ingestion/              reader.py, validator.py, sampler.py
│   │   ├── profiling/              stats.py, patterns.py, sketches.py, embeddings.py, profiler.py
│   │   ├── semantic_types/         taxonomy.py, rules.py, features.py, model.py, train.py
│   │   ├── matching/               blocking.py, features.py, baselines.py, model.py, assignment.py, train.py
│   │   ├── joins/                  features.py, viability.py, train.py
│   │   ├── graph/                  builder.py
│   │   ├── export/                 schema.py, builder.py
│   │   ├── synthetic/              generator.py, perturbations.py
│   │   ├── feedback/               store.py, validation.py
│   │   ├── retraining/             trigger.py, gate.py, pipeline.py
│   │   ├── monitoring/             drift.py, logging.py
│   │   ├── evaluation/             metrics.py, evaluate.py, ablation.py
│   │   └── registry/               mlflow_registry.py
│   ├── api/
│   │   ├── main.py, dependencies.py, errors.py, schemas.py
│   │   └── routes/                 health.py, datasets.py, profile.py, match.py,
│   │                               joins.py, dna.py, feedback.py, monitoring.py
│   └── tests/                      unit/, api/, model/, golden/
├── data/                           raw/, processed/, synthetic/, feedback/
├── models/
├── reports/
├── docs/                           architecture.md, data_sheet.md, model_cards/
├── scripts/                        tasks.py
└── frontend/                       (frontend owner)

Rules:
1. In `frontend/` create only `.gitkeep`. My partner builds it.
2. Python files: a one-line docstring saying what the module will do. No logic yet. Add `__init__.py` to every
   Python package (inside src/datadna, api, api/routes).
3. Empty folders (data/*, models, reports, docs/model_cards, tests/*) get `.gitkeep`.
4. contracts/mocks/*.json: copy the JSON from CLAUDE.md section 11 exactly. contracts/README.md: copy section 7.
5. contracts/sample_data: three CSVs with 20 rows of obviously fake customers, matching the mock column names.
   Same 20 customers and ids in all three, different order. city/location hold city names, Address holds a full
   fake address, Contact has mixed phone formats and one empty value.
6. .gitignore: .env, .venv, __pycache__, mlruns, mlflow.db, *.db, and the contents of data/*, models/ and
   reports/, while keeping `.gitkeep` and `*.dvc` files trackable.
7. pyproject.toml: package `datadna` in src layout, Python >=3.11, dev extras pytest and ruff. No other
   dependencies yet. .env.example, params.yaml, dvc.yaml, Docker files, CI: minimal placeholders with comments
   that do not break parsing.
8. README.md: project summary, folder ownership, branch workflow.
9. Do not install anything, do not commit, do not push.

When finished, print the file tree, check that every mock file parses as JSON, and list anything you could not do.
