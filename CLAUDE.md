# CLAUDE.md: DataDNA full project context

This is the single source of truth. Read it before any work. Only the backend owner edits it.

## 1. Project
**DataDNA: ML-based automated dataset understanding, schema matching and relationship discovery.**
BS Data Science final year project (ML + MLOps). About 8 weeks, 2-3 days per week.

Organisations hold many CSV/Excel files that name the same concept differently and do not document relationships.
DataDNA (1) profiles each column, (2) predicts its semantic type, (3) matches equivalent columns across datasets,
(4) finds join keys, (5) scores whether a join is meaningful and its cardinality, (6) exports a versioned JSON
profile plus relationship graph, and (7) learns from human accept/reject feedback through a gated retraining loop.

Running example: `customer_id / client_no / CustomerID` are one concept. `city` vs `Address` is only a **partial**
match and must be flagged, not forced.

Research questions:
- RQ1: Do name + value + embedding signals together beat any single signal?
- RQ2: Does a learned join score beat raw value-overlap thresholds?
- RQ3: How much does human feedback improve quality per batch, and precision at the top of the list?
- RQ4: How robust is the system to abbreviations, typos, format changes and missing values?

## 2. Scope
**MVP (finish by week 7):** CSV and single-sheet Excel (up to about 200k rows, sampled); profiling; type classifier;
pairwise column matching; join discovery with viability and cardinality; DataDNA JSON and graph; Streamlit review UI
with feedback; Git, DVC, MLflow, tests, GitHub Actions, Docker, FastAPI, drift report, gated retraining.

**Only if time remains:** record linkage, active learning, multi-sheet/multilingual, composite keys, local-model
column descriptions.

**Never:** data cleaning tool, chatbot, single-dataset prediction, automatic merging, private data, paid APIs.

## 3. Architecture
```
Streamlit UI (frontend/)
      |  HTTP + JSON only (section 7)
FastAPI (backend/api/)          thin layer, no ML logic
      |
datadna package (backend/src/datadna/)
  ingestion -> profiling -> semantic_types -> matching -> joins -> graph + export
                                   |
  feedback (SQLite) -> retraining -> MLflow registry -> served by alias
                                   |
                             monitoring (Evidently)
```
Rules: the frontend never imports `datadna` and never reads the database or model files.

## 4. ML design
- **Ingestion:** detect encoding and delimiter, coerce types, sample.
- **Profiling:** dtype, null/distinct/uniqueness ratios, numeric stats, lengths, date patterns; regex shares (email,
  phone, URL, postal, date, currency, UUID, ID); character classes; up to 1,000 distinct values, MinHash, hashed
  n-grams; normalised header tokens; small MiniLM embeddings of header and value sample.
- **Types (18):** person_name, id, email, phone, address, city, country, postal_code, date, datetime, amount,
  quantity, percentage, category, boolean, free_text, url, other. Gradient-boosted trees vs logistic regression and
  regex baselines; calibrated; abstain on low confidence. Header-masking experiment.
- **Matching:** block by compatible type or embedding top-k. Features in ablation groups: name (Jaro-Winkler, token
  Jaccard, edit distance, header cosine), value (MinHash Jaccard/containment, n-gram overlap, value cosine),
  distribution (null, uniqueness, length, KS/Wasserstein), type agreement. Logistic regression, random forest,
  LightGBM; isotonic/Platt calibration; Hungarian assignment. Partial matches (e.g. city/address) come from an
  explicit rule on top of the binary classifier.
- **Matching baselines:** exact name, fuzzy name, overlap only, embedding only, Valentine-style matcher.
- **Joins:** containment both ways, uniqueness per side, cardinality, nulls, format agreement, match probability.
  Model vs containment-threshold rule. Flag N:M explosion, low-cardinality chance overlap, key format mismatch.
- **Graph:** NetworkX; join edges weighted by viability; concept clusters as connected components.
- **Export:** pydantic-validated, versioned DataDNA JSON.

## 5. Data, evaluation, MLOps, ethics
- **Data:** open government portals, UCI, OpenML, relational sets with keys (CTU, Northwind, Chinook, Sakila),
  Valentine benchmarks. Check and record every licence. Faker generator with planted ground truth and
  easy/medium/hard perturbations (renames, split/merge columns, formats, subsampling, typos, nulls, distractors).
- **Splits:** by dataset/scenario family, never random column pairs. Hold out one public family completely.
  Report synthetic and public results separately.
- **Metrics:** types: accuracy, macro-F1, confusion matrix, abstention. Matching: P/R/F1, Precision@k,
  Recall@GroundTruthSize, MRR, PR-AUC. Joins: PR-AUC, F1, cardinality accuracy, false-join rate at top-k.
  Calibration: ECE, Brier, reliability curve. System: latency, memory, throughput, coverage.
- **Also:** ablations, error analysis, mean and std over seeds or grouped CV, simulated feedback with 0/10/20%
  noise, then a small pilot with 3-5 people.
- **Reproducibility:** Git (main, dev, feature branches, conventional commits), DVC, pinned environment, fixed seeds.
  DVC stages: generate_data, profile, build_features, train_type_clf, train_matcher, train_join_scorer, evaluate.
- **Tracking:** MLflow + Optuna. Registry uses **aliases** (`champion`/`challenger`), not the deprecated stages the
  proposal mentions. In the API contract, alias `production` means the champion shown to users.
- **CI:** ruff, pytest, pandera checks, model gates, invariance and golden tests, smoke training, Docker build.
- **Retraining:** triggered by enough validated feedback or drift. Promote only if the challenger beats the champion
  on the frozen benchmark and feedback holdout with no slice regression; otherwise archive with reason. Rollback =
  alias change. Model card and data sheet per release.
- **Ethics:** public/synthetic data only; do not store raw values in profiles or log them; show confidence; outputs
  are suggestions; warn about quasi-identifier joins (re-identification risk).

## 6. Folder structure and ownership
```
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
```
```
frontend/
├── README.md
├── PROGRESS.md
├── requirements.txt
├── Dockerfile
├── .env.example
├── .streamlit/config.toml
├── app.py                      entry point, st.navigation
├── views/                      home.py, upload.py, profile.py, matches.py,
│                               joins.py, graph.py, export.py, monitoring.py
├── components/                 mock_banner.py, confidence_badge.py, evidence_table.py,
│                               suggestion_card.py, graph_view.py
├── services/                   __init__.py, api_client.py, mock_client.py, client_factory.py
├── state/                      __init__.py, session.py
├── assets/
└── tests/                      test_mock_client.py, test_views_smoke.py
```
- **Backend owner:** everything except `frontend/`.
- **Frontend owner:** `frontend/` only.
- `contracts/` changes need both to agree; the backend owner makes the edit.

## 7. API contract v0.1
Base URL `http://localhost:8000`. JSON, snake_case. All scores are 0 to 1.

| Method and path | Request | Response mock |
|---|---|---|
| GET /health | none | health |
| GET /model-info | none | model_info |
| POST /datasets | multipart, field `files` (repeatable) | datasets |
| GET /datasets | none | datasets |
| POST /profile | `{"dataset_ids": [..]}` | profile |
| POST /match | `{"dataset_ids": [..]}` (2 or more) | match |
| POST /joins | `{"dataset_ids": [..]}` (2 or more) | joins |
| POST /dna | `{"dataset_ids": [..]}` | dna |
| POST /feedback | `{"suggestion_id", "suggestion_type", "decision", "reviewer_id"}` | feedback |
| GET /feedback/summary | none | feedback_summary |
| GET /monitoring/drift | none | drift |

- `suggestion_type`: match, join. `decision`: accept, reject, unsure. `status`: suggested, accepted, rejected, unsure.
- `match_kind`: equivalent, partial. `cardinality`: 1:1, 1:N, N:1, N:M.
- Column reference: `<dataset_id>.<column>`. Split at the **first** dot; dataset ids contain no dots.
- Errors: `{"error": {"code": "...", "message": "..."}}` with 400 bad file, 404 unknown dataset, 413 too large,
  422 invalid request, 503 model not loaded. Override FastAPI's default 422 body to match.
- Limits: .csv and .xlsx, 50 MB per file, 10 files.
- Endpoints for datasets, feedback summary and drift are additions to the proposal, needed by the UI.
- The backend stores feature vector and model version against `suggestion_id`; the UI sends only the four fields.

## 8. Frontend specification (partner)
Streamlit, as in the approved proposal. Python 3.11. Libraries: streamlit, requests, pandas, networkx, pyvis,
python-dotenv, pytest.

**Data access:** views call one interface from `services/client_factory.py`. `DATADNA_USE_MOCK=true` returns
`mock_client` (reads `contracts/mocks`, override path with `DATADNA_MOCKS_DIR`); `false` returns `api_client`
(`DATADNA_API_URL`, 120 s timeout). Both have identical methods: health, model_info, upload_datasets,
list_datasets, profile, match, joins, dna, send_feedback, feedback_summary, drift.

**Session state:** dataset_ids, reviewer_id (pseudonym), cached profile/match/joins results, decisions.

| Page | Must show |
|---|---|
| Home | what DataDNA does, pipeline steps, API status |
| Upload | multi-file upload, size/type checks, dataset list, selection |
| Profile | per dataset column table: type, confidence, abstained, null and distinct ratio; quality flags |
| Matches | cards sorted by probability, partial badge, evidence, Accept/Reject/Unsure; concept clusters |
| Joins | viability, cardinality, evidence, risk warnings, explanation, Accept/Reject/Unsure |
| Graph | PyVis: datasets as nodes, joins as edges (width = viability), filter by threshold |
| Export | formatted DataDNA JSON and download button |
| Monitoring | model versions and metrics, feedback counts, drift status |

**UI rules:** show a clear "MOCK DATA" banner in mock mode (mock numbers are never results). Every page handles
empty, loading and error states. Never present a suggestion as certain. Do not use colour alone for confidence.

**Done when:** all pages work in mock mode, then with the real API by changing only the environment variable.

## 9. Plan
| Week | Backend | Frontend |
|---|---|---|
| 1 | repo, environment, DVC, MLflow, CI, schema, datasets and licences | skeleton, mock client, navigation |
| 2 | synthetic generator, profiler, tests | Upload, Profile |
| 3 | type classifier, calibration | Matches |
| 4 | matcher, baselines, first ablation | Joins |
| 5 | join scorer, graph, export | Graph, Export |
| 6 | FastAPI, SQLite feedback, Docker | connect to real API, feedback |
| 7 | drift, retraining gate, experiments, robustness | Monitoring, polish |
| 8 | report, model card, data sheet | slides, demo video, viva practice |

If weeks 3-5 slip, drop extras first; never drop evaluation or the retraining gate. Last resort: fewer types and
two-dataset matching only.

## 10. Working rules
- Python 3.11. Type hints, short docstrings, ruff, tests with each module. Config in `params.yaml`.
- One small step at a time; show a plan before large changes; do not invent features outside this file.
- Branches `feat/backend-*` and `feat/frontend-*` -> pull request into `dev` -> `main` at weekly milestones.
- Never commit data, models, `.env` or secrets. Never report a metric that was not actually measured.

## 11. Mock files (create exactly as written)
### contracts/mocks/health.json
```json
{"status": "ok", "version": "0.1.0", "models_loaded": true}
```

### contracts/mocks/model_info.json
```json
{
 "models": [
  {
   "name": "type_clf",
   "version": "mock",
   "alias": "production",
   "trained_at": "2026-12-21T10:00:00Z",
   "metrics": {}
  },
  {
   "name": "matcher",
   "version": "mock",
   "alias": "production",
   "trained_at": "2026-12-21T10:00:00Z",
   "metrics": {}
  },
  {
   "name": "join_scorer",
   "version": "mock",
   "alias": "production",
   "trained_at": "2026-12-21T10:00:00Z",
   "metrics": {}
  }
 ]
}
```

### contracts/mocks/datasets.json
```json
{
 "datasets": [
  {"id": "ds_a", "name": "customers_a.csv", "rows": 20, "columns": 4},
  {"id": "ds_b", "name": "customers_b.csv", "rows": 20, "columns": 4},
  {"id": "ds_c", "name": "customers_c.csv", "rows": 20, "columns": 4}
 ]
}
```

### contracts/mocks/profile.json
```json
{
 "datasets": [
  {
   "id": "ds_a",
   "name": "customers_a.csv",
   "rows": 20,
   "columns": [
    {
     "name": "customer_id",
     "dtype": "integer",
     "semantic_type": "id",
     "type_confidence": 0.97,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "customer_name",
     "dtype": "string",
     "semantic_type": "person_name",
     "type_confidence": 0.95,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "phone_number",
     "dtype": "string",
     "semantic_type": "phone",
     "type_confidence": 0.98,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "city",
     "dtype": "string",
     "semantic_type": "city",
     "type_confidence": 0.93,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 0.3}
    }
   ]
  },
  {
   "id": "ds_b",
   "name": "customers_b.csv",
   "rows": 20,
   "columns": [
    {
     "name": "client_no",
     "dtype": "integer",
     "semantic_type": "id",
     "type_confidence": 0.91,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "full_name",
     "dtype": "string",
     "semantic_type": "person_name",
     "type_confidence": 0.96,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "mobile",
     "dtype": "string",
     "semantic_type": "phone",
     "type_confidence": 0.97,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "location",
     "dtype": "string",
     "semantic_type": "city",
     "type_confidence": 0.82,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 0.3}
    }
   ]
  },
  {
   "id": "ds_c",
   "name": "customers_c.csv",
   "rows": 20,
   "columns": [
    {
     "name": "CustomerID",
     "dtype": "integer",
     "semantic_type": "id",
     "type_confidence": 0.96,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "Name",
     "dtype": "string",
     "semantic_type": "person_name",
     "type_confidence": 0.94,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "Contact",
     "dtype": "string",
     "semantic_type": "phone",
     "type_confidence": 0.88,
     "abstained": false,
     "profile": {"null_ratio": 0.05, "distinct_ratio": 0.95}
    },
    {
     "name": "Address",
     "dtype": "string",
     "semantic_type": "address",
     "type_confidence": 0.9,
     "abstained": false,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    }
   ]
  }
 ],
 "quality_flags": [{"column": "ds_c.Contact", "issue": "mixed_formats"}]
}
```

### contracts/mocks/match.json
```json
{
 "matches": [
  {
   "suggestion_id": "m_001",
   "from": "ds_a.customer_id",
   "to": "ds_b.client_no",
   "probability": 0.93,
   "match_kind": "equivalent",
   "evidence": {"name_sim": 0.21, "value_sim": 0.96, "embedding_sim": 0.71, "type_agreement": true},
   "status": "suggested"
  },
  {
   "suggestion_id": "m_002",
   "from": "ds_a.customer_name",
   "to": "ds_b.full_name",
   "probability": 0.95,
   "match_kind": "equivalent",
   "evidence": {"name_sim": 0.55, "value_sim": 0.9, "embedding_sim": 0.86, "type_agreement": true},
   "status": "suggested"
  },
  {
   "suggestion_id": "m_003",
   "from": "ds_a.phone_number",
   "to": "ds_b.mobile",
   "probability": 0.94,
   "match_kind": "equivalent",
   "evidence": {"name_sim": 0.3, "value_sim": 0.9, "embedding_sim": 0.79, "type_agreement": true},
   "status": "suggested"
  },
  {
   "suggestion_id": "m_004",
   "from": "ds_a.city",
   "to": "ds_c.Address",
   "probability": 0.48,
   "match_kind": "partial",
   "evidence": {"name_sim": 0.12, "value_sim": 0.35, "embedding_sim": 0.52, "type_agreement": false},
   "status": "suggested"
  }
 ],
 "concept_clusters": [
  {"concept": "customer_identifier", "members": ["ds_a.customer_id", "ds_b.client_no"], "confidence": 0.93},
  {"concept": "person_name", "members": ["ds_a.customer_name", "ds_b.full_name"], "confidence": 0.95},
  {"concept": "phone_number", "members": ["ds_a.phone_number", "ds_b.mobile"], "confidence": 0.94}
 ]
}
```

### contracts/mocks/joins.json
```json
{
 "joins": [
  {
   "suggestion_id": "j_001",
   "from": "ds_a.customer_id",
   "to": "ds_b.client_no",
   "cardinality": "1:1",
   "viability": 0.91,
   "evidence": {"containment_from_to": 0.96, "containment_to_from": 0.96, "uniqueness_from": 1.0, "uniqueness_to": 1.0},
   "risks": [],
   "explanation": "Containment 0.96, both keys unique, 1:1",
   "status": "suggested"
  },
  {
   "suggestion_id": "j_002",
   "from": "ds_a.city",
   "to": "ds_b.location",
   "cardinality": "N:M",
   "viability": 0.12,
   "evidence": {"containment_from_to": 1.0, "containment_to_from": 1.0, "uniqueness_from": 0.3, "uniqueness_to": 0.3},
   "risks": ["row_explosion", "low_cardinality_overlap"],
   "explanation": "Values overlap but neither side is a key",
   "status": "suggested"
  }
 ]
}
```

### contracts/mocks/dna.json
```json
{
 "datadna_version": "0.1",
 "generated_at": "2026-12-21T10:00:00Z",
 "model_versions": {"type_clf": "mock", "matcher": "mock", "join_scorer": "mock"},
 "datasets": [
  {
   "id": "ds_a",
   "rows": 20,
   "columns": [
    {
     "name": "customer_id",
     "semantic_type": "id",
     "type_confidence": 0.97,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "customer_name",
     "semantic_type": "person_name",
     "type_confidence": 0.95,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "phone_number",
     "semantic_type": "phone",
     "type_confidence": 0.98,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "city",
     "semantic_type": "city",
     "type_confidence": 0.93,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 0.3}
    }
   ]
  },
  {
   "id": "ds_b",
   "rows": 20,
   "columns": [
    {
     "name": "client_no",
     "semantic_type": "id",
     "type_confidence": 0.91,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "full_name",
     "semantic_type": "person_name",
     "type_confidence": 0.96,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "mobile",
     "semantic_type": "phone",
     "type_confidence": 0.97,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "location",
     "semantic_type": "city",
     "type_confidence": 0.82,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 0.3}
    }
   ]
  },
  {
   "id": "ds_c",
   "rows": 20,
   "columns": [
    {
     "name": "CustomerID",
     "semantic_type": "id",
     "type_confidence": 0.96,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "Name",
     "semantic_type": "person_name",
     "type_confidence": 0.94,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    },
    {
     "name": "Contact",
     "semantic_type": "phone",
     "type_confidence": 0.88,
     "profile": {"null_ratio": 0.05, "distinct_ratio": 0.95}
    },
    {
     "name": "Address",
     "semantic_type": "address",
     "type_confidence": 0.9,
     "profile": {"null_ratio": 0.0, "distinct_ratio": 1.0}
    }
   ]
  }
 ],
 "concept_clusters": [
  {"concept": "customer_identifier", "members": ["ds_a.customer_id", "ds_b.client_no"], "confidence": 0.93},
  {"concept": "person_name", "members": ["ds_a.customer_name", "ds_b.full_name"], "confidence": 0.95},
  {"concept": "phone_number", "members": ["ds_a.phone_number", "ds_b.mobile"], "confidence": 0.94}
 ],
 "relationships": [
  {
   "from": "ds_a.customer_id",
   "to": "ds_b.client_no",
   "cardinality": "1:1",
   "viability": 0.91,
   "evidence": {"containment_from_to": 0.96, "containment_to_from": 0.96, "uniqueness_from": 1.0, "uniqueness_to": 1.0},
   "status": "suggested",
   "reviewed_by_human": false
  },
  {
   "from": "ds_a.city",
   "to": "ds_b.location",
   "cardinality": "N:M",
   "viability": 0.12,
   "evidence": {"containment_from_to": 1.0, "containment_to_from": 1.0, "uniqueness_from": 0.3, "uniqueness_to": 0.3},
   "status": "suggested",
   "reviewed_by_human": false
  }
 ],
 "quality_flags": [{"column": "ds_c.Contact", "issue": "mixed_formats"}]
}
```

### contracts/mocks/feedback.json
```json
{"feedback_id": "f_001", "status": "stored"}
```

### contracts/mocks/feedback_summary.json
```json
{"total": 0, "accept": 0, "reject": 0, "unsure": 0}
```

### contracts/mocks/drift.json
```json
{"generated_at": null, "status": "not_available", "drifted_features": 0, "total_features": 0}
```

## 12. Progress log
- 2026-12-21: Proposal reviewed. Architecture, folder structure and API contract v0.1 defined.
- 2026-12-21: Backend owner reports the repository skeleton is done.
- **Current:** Step 2 = backend environment, config, DVC, MLflow, tests, CI (branch `feat/backend-setup`).
- **Next:** Step 3 = type taxonomy, DataDNA schema and API pydantic schemas (checked against `contracts/mocks`).

## 13. Environment decisions
- Backend uses `uv`: `backend/pyproject.toml` + committed `backend/uv.lock`, run from repo root with
  `uv run --project backend <command>`. The frontend keeps its own `requirements.txt`.
- MLflow tracking and registry: `sqlite:///mlflow.db` in the repo root (not committed).
- DVC local remote: `../datadna-dvc-storage` (outside the repo).
- Heavy ML libraries are added only in the step that first needs them.
