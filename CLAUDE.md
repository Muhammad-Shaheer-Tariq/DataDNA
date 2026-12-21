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
- 2026-12-21 — Step 2 implemented on `feat/backend-setup` (`5383afb`). Added the locked uv environment,
  validated configuration, local DVC remote, MLflow helper, unit tests and GitHub Actions for Ruff and pytest.
  DVC pipeline stages remain pending.
- 2026-12-21 — Step 3 implemented on `feat/backend-schemas`. Added the shared 18-label SemanticType,
  DataDNA export v0.1 and HTTP request, response and error schemas. The DNA response reuses the export.
  Locked Ruff passed and all 38 backend tests passed locally, including round trips for all ten mocks,
  invalid inputs, dotted column names and directional cardinalities. No fixture discrepancies found.
  Multipart file checks and custom 422 responses remain route work.

- 2026-12-21 — Step 4 documented eight public families and licence evidence in `docs/data_sheet.md`.
  Locked Ruff passed and all 38 backend tests passed before editing. Sakila is reserved for final evaluation.
  No data downloaded. Release pins, DDL and semantic label review remain pending. Air Quality has conflicting
  use terms, Chinook media rights are unconfirmed and Valentine archive and source licences remain unverified.
  Independent public schema-matching evaluation is still needed.

- 2026-12-21 — Week 2 Step 5 added the synthetic smoke benchmark in
  `backend/src/datadna/synthetic/{generator,perturbations}.py`, sizes in `params.yaml` and
  `backend/src/datadna/config.py`, the generate task in `scripts/tasks.py`, Faker in
  `backend/{pyproject.toml,uv.lock}`, `backend/tests/unit/test_synthetic.py` and instructions in
  `docs/data_sheet.md`. Ran locked generation with seed 42 and inspected the manifest, headers and row
  counts for 27 CSVs across nine scenarios. Locked Ruff and all 40 tests passed. Generated artifacts
  stay ignored. Three families cover all 18 types collectively and support smoke testing only.
  No training or DVC stages implemented.
- 2026-12-21 — Step 6 implemented in `backend/src/datadna/ingestion/{reader,validator,sampler}.py`
  and `profiling/{stats,patterns,profiler}.py`. Added `backend/tests/unit/test_ingestion_profile.py`
  and locked openpyxl and defusedxml in the backend project. Step 5 preflight passed both tests and
  confirmed three isolated split families, nine scenarios and 27 CSVs. The default CSV-only profile
  smoke run counted 8,682 rows and retained all 8,682. Locked Ruff and all 60 tests passed locally.
- 2026-12-22 — Step 7 added private sketches and an optional CPU encoder in
  backend/src/datadna/profiling/{sketches,embeddings,profiler}.py, settings in config.py and params.yaml,
  the embeddings extra in backend/pyproject.toml and uv.lock, smoke tasks in scripts/tasks.py and
  backend/tests/unit/test_internal_features.py. Locked Ruff passed before and after. Preflight passed
  60 tests in 7.13s. Final suite passed 73 tests in 6.16s including 13 offline feature tests.
  The synthetic CSV smoke run covered 27 tables and 132 columns. Adapter behavior passed offline.
  Local weights were absent during the initial run. Next proposed work is Week 3
  semantic type features and baselines. Starter families alone cannot support generalisation claims.

- 2026-12-22 — Optional MiniLM environment fix. Regenerated backend/uv.lock with uv after adding
  Torch to the embeddings extra in backend/pyproject.toml. Verified Python 3.11 Linux x86_64
  Torch 2.16.0+cpu with no CUDA build or NVIDIA, CUDA or Triton dependencies. Fetched all ten
  pinned files. Offline minilm-smoke passed on 27 synthetic tables and 132 columns. A separate
  real CPU inference produced 384 finite components. Fresh dev-only sync excluded Torch,
  Transformers and Sentence Transformers. Locked Ruff passed and all 73 tests passed in 9.64s.

### Step 6 reader and profile conventions

Call `profile_dataset(read_dataset(path))` using `datadna.profiling.profiler` and
`datadna.ingestion.reader`. Only pass data files. No labels or semantic predictions enter the profile.

- File limit is the lower of configured max_file_mb and 50 MiB. CSV tries UTF-8 with optional BOM,
  then Windows-1252 only for BOM-less decoding failures. The widest strictly parsed header selects
  comma, semicolon, tab or pipe in tie order. Ambiguous encodings and delimiters can be misidentified.
  Trim headers and reject blank or case-insensitive duplicates. Preserve nonblank text including
  leading zeros and literal NA. Missing, empty and whitespace-only cells are null.
- Read one XLSX worksheet in read-only mode. Reject formulas, error cells and external links.
  Numeric display masks such as padded zeros are lost. Date-formatted Excel numbers may decode
  as dates. Use text cells for exact identifiers. Caps include 1,024 columns, 512 archive entries,
  128 MiB expanded archive, 16 MiB metadata, four million worksheet cells and 64 Mi decoded characters.
- Validate each row before seeded reservoir sampling and consume the whole input. Retain at most
  max_rows and four million cells in source order. Report total_rows and sampled_rows separately.
  All column summaries use retained rows. Null ratio uses sampled rows. Distinct ratio counts distinct
  non-null strings divided by non-null observations. Uniqueness uses singleton observations over the
  same denominator. Pattern shares also use that denominator and may overlap. Character shares use
  total characters. Numeric std is population standard deviation. Physical dtype is conservative.
- Zero denominators yield zero. Empty and all-null columns use dtype empty and null numeric and length
  summaries. Null ratio is zero for header-only input and one for nonempty all-null columns.

### Step 7 internal features and optional setup

Use `internal_features(dataset, config, encoder=None)` with the ingestion configuration. Results
follow column order. Keep these sensitive features internal and ephemeral. Never include them in
API, export or basic profile responses. Compare only matching versions, seeds, row budgets, sketch
settings and, for vectors, encoder revisions. Missing vectors carry a status and a null vector.

- Strip surrounding whitespace and case-fold without parsing or removing punctuation or leading zeros.
  Ignore blanks. Rank distinct values by seeded BLAKE2b and retain the lowest 1,000 at most. Record
  the retained count and cap flag. Both sketches and optional value embeddings use that sample.
- MinHash uses 128 rank lanes from SHAKE-256. Approximate Jaccard estimates overlap of sampled sets
  only. Empty or incompatible signatures return None. It establishes neither directional containment
  nor join validity. Character 2–4 grams use seeded BLAKE2b hashing into 512 L2-normalized bins,
  with None for no grams. Configure budgets under `sketches` in params.yaml.
- Header input is limited to 128 normalized characters. Only approved public or synthetic benchmark
  callers may set `approved_benchmark=True`. Keep this off for uploads. Value input uses at most
  16 strings of 64 characters each and 512 characters overall. Each available vector is separately
  unit normalized with 384 dimensions. No inference service or automatic model download is used.

Run `uv run --project backend --locked --extra dev python scripts/tasks.py features-smoke` from the root.

Optional setup uses the [Apache-2.0 MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Only the embeddings extra requests Torch.
Linux and Windows resolve Torch 2.16.0 from the explicit PyTorch CPU index. Other platforms
use PyPI, as do unrelated dependencies. Run the following from the repository root with network
access once per environment and cache. The first command installs the locked dependencies.
The second fetches only the allowlisted public model files into the ignored revision directory.
It reads no datasets. Use the same uv cache for subsequent offline runs.

```sh
uv sync --project backend --locked --extra dev --extra embeddings
uv run --project backend --locked --extra embeddings python - <<'PYTHON'
from pathlib import Path
from huggingface_hub import snapshot_download
from datadna.profiling.embeddings import FILES, MODEL, REVISION, LocalMiniLM

snapshot_download(repo_id=MODEL, revision=REVISION, allow_patterns=list(FILES),
                  local_dir=LocalMiniLM(Path.cwd()).path, token=False)
PYTHON
```

Then run the real CPU smoke test on temporary synthetic data from the repository root.

```sh
HF_HUB_OFFLINE=1 uv run --offline --project backend --locked --extra embeddings python scripts/tasks.py minilm-smoke
```

**Remaining Week 1 work** awaits the frontend owner's mock client and navigation verification.

### Completion checklist

The backend owner requests that this section stay current through final delivery. After each requested backend
step, record the date, changes, checks actually run and any gaps. Update the next task and tick only verified
milestones. Use the frontend owner's progress reports or integrated work for UI updates. Stop after the requested step.

- [x] Week 1 — Repository skeleton and backend setup (`102521f`, `5383afb`).
- [x] Week 1 — Step 3 taxonomy, export and API schemas verified against all ten mocks.
- [x] Week 1 — Step 4 public dataset catalogue and licence record.
- [ ] Week 1 — Verify the mock client and navigation.
- [x] Week 2 — Step 5 generate and test the synthetic smoke benchmark.
- [x] Week 2 — Step 6 CSV/single-sheet XLSX ingestion, sampling and basic profiling.
- [x] Week 2 — Step 7 private sketches and optional embedding adapter verified offline.
- [x] Week 2 — Verify real MiniLM inference offline on Linux x86_64 CPU.
- [ ] Week 2 — Verify Upload and Profile.
- [ ] Week 3 — Evaluate type baselines, calibration and abstention. Verify Matches in mock mode.
- [ ] Week 4 — Compare matchers and baselines, run the first ablation and test partial matches. Verify Joins.
- [ ] Week 5 — Evaluate join viability and cardinality, test risk flags and validate graph and JSON exports.
      Verify Graph and Export.
- [ ] Week 6 — Test FastAPI and SQLite feedback in Docker. Verify the UI against the real API.
- [ ] Week 7 — Verify drift reporting, retraining gates and rollback. Reproduce the DVC pipeline and complete
      section 5 evaluations, including robustness and feedback experiments. Verify Monitoring and all eight pages.
- [ ] Week 8 — Finish the report covering RQ1–RQ4, model cards, data sheet, slides, demo video and viva practice.

## 13. Environment decisions
- Backend uses `uv`: `backend/pyproject.toml` + committed `backend/uv.lock`, run from repo root with
  `uv run --project backend <command>`. The frontend keeps its own `requirements.txt`.
- MLflow tracking and registry: `sqlite:///mlflow.db` in the repo root (not committed).
- DVC local remote: `../datadna-dvc-storage` (outside the repo).
- Heavy ML libraries are added only in the step that first needs them.

## 14. MVP checkpoints · 2026-12-22

### 1. Grouped development and models

Preflight locked dev Ruff, pytest (73 passed), diff check and real offline minilm-smoke passed.
Added the grouped generator, shared feature extraction, assignment, calibration, classifiers, DVC
stages and local MLflow registry. From the repository root in the locked dev + embeddings environment
ran `dvc repro train`, `python -m datadna.evaluation.pipeline register`, `pytest -q backend/tests/model`
(2 passed) and `ruff check backend scripts` (passed). Model choices on education and utility after
transit calibration, seed 42, bootstrap champion v1 for each task:

| Task | Training families | Validation | MLflow run |
|---|---|---|---|
| Type forest | retail, library, hotel | macro F1 0.930736 | b1429d7c4d324e49b1835abcb0091901 |
| Match logistic | sports, clinic | binary F1 1.0 | e8e8753a9782489899404c9de034943d |
| Join logistic | music, lab | binary F1 1.0 | d6916b63e31947c898dc45879c38474e |

Each upstream estimator trains on separate families. Validation selects models and is not a final
estimate. These synthetic templates share perturbations and have easy negatives. Inventory, rail
and Sakila reserved until final evaluation. UI checkout contains only .gitkeep. Docker unavailable.

### 2. Local application

Implemented the v0.1 routes, registry-backed service, NetworkX components and weighted graph,
validated export, SQLite feedback and a KS drift diagnostic. Ran
`python -m uvicorn api.main:app --app-dir backend --host 127.0.0.1 --port 8000` and
`python scripts/demo.py`. Three sample uploads produced 11 matches, 10 joins and four clusters
from the three v1 champions. Two simulated accepts persisted and changed review state in export.
The latest pair sample triggered drift. Locked pytest backend/tests/api passed 2 tests outside
the socket-restricted sandbox. Dockerfile and Compose prepared. `docker compose up --build -d`
could not run because Docker is absent. No Streamlit checkout to verify. Single-worker demo only.
Freeze v1 choices and thresholds before final testing, including the registered header encoder setting.

### 3. Gate, evaluation and handoff

The grouped release has 12 families, 36 scenarios and 108 tables. Compared all six frozen artifact
hashes and verified all three main artifacts matched the registry byte for byte after rebuilding.
Ran `python -m datadna.evaluation.pipeline test`, `python scripts/diagnostics.py`,
`python scripts/sakila.py`, `python scripts/measure_local.py` and
`python -m datadna.retraining.pipeline simulate`. Reproduced the evaluation via
`dvc repro --single-item evaluate` between unfreeze and freeze. DVC status reported up to date.

- Inventory and rail scored 1.0 type macro-F1 (ten classes present), 1.0 equivalent match F1 and
  1.0 join F1. Removing value and distribution features reduced matching F1 to 0.7083. No evidence
  of incremental embedding benefit on these templates.
- Verified the Oracle archive hash, DDL and projected relationships. Three true positives and four
  false positives on nine Sakila key directions gave F1 0.60 versus containment 0.50.
- Validated votes, simulated feedback noise, compared frozen development, subscription holdout and
  family/difficulty slices. Matcher v2 was archived after a registry version type mismatch.
  After correcting it, matcher v3 and join v2 tied and were archived. Champions stayed at v1.
  A temporary real SQLite MLflow registry verified promotion and rollback. No human participants.
  Perfect development F1 prevents strict promotion on this panel. A harder gate panel is needed.
- Added CI steps, README reproduction and frontend commands, data sheet, architecture notes,
  docs/model_cards/release-1.md, docs/experiments.md and docs/demo.md. Ignored local reports are
  under reports/mvp. Peak local RSS on the three sample files was 681.5 MiB.
- Final locked dev checks used `uv run --offline --project backend --locked --extra dev` followed
  by `ruff check backend scripts`, `pytest backend/tests` and `python scripts/tasks.py features-smoke`.
  Ruff passed. 83 tests passed, one Starlette TestClient deprecation warning. Smoke processed 27
  starter tables and 132 columns. `git --no-pager diff --check` passed.
- Pending independent Docker/Compose and GitHub Actions execution, partner UI and Week 1 navigation
  verification, human pilot and external schema-matching evaluation. Valentine metadata timed out.
  Do not mark the complete project or frontend milestones verified.

## 15. Backend release audit · 2026-12-22

**Blocked on external verification (Docker, CI, frontend UI, human pilot).** See
[backend release checklist](docs/backend_release_checklist.md) for commands, run IDs, metrics,
handoff and inventory. Audited on branch `feat/backend-schemas` (base HEAD
`57b6bb3354ce67e1cb3cf36889c2cc98cb11ccfc`, plus release-audit docs, scripts, tests, and the
serving-only `key_policy.py` guard).

### Verification run (current working tree)
- **Ruff & whitespace:** Fixed 7 lint errors introduced by the uncommitted `key_policy.py` wiring
  (`backend/src/datadna/key_policy.py`, `backend/src/datadna/service.py`, `scripts/release_eval.py`:
  import ordering, unused `join_features`/`pair` imports, two long lines). Re-verified below.
- **Tests:** Locked offline `pytest backend/tests` passed 84 tests in 6.84 s (one Starlette
  `TestClient` deprecation warning). Includes unit, API, governance, grouped model, and
  `test_release_panel.py`.
- **DVC & registry:** `dvc status` reported data and pipelines up to date (`evaluate` remains
  frozen). All six hashes in `reports/mvp/freeze.sha256` passed. All three v1 champion aliases
  (`datadna_type_clf`, `datadna_matcher`, `datadna_join_scorer`) and their model/validation
  artifacts matched `models/release/` byte for byte.
- **Isolated API check (`scripts/release_api.py`):** Passed on loopback Uvicorn against a
  read-only backup copy of `mlflow.db` and temp feedback DB: 3 uploads, 11 matches, 10 joins,
  4 clusters, 422 error envelope (`invalid_request`), `drift_detected`, and 2 simulated accepts
  persisted across connection reopen.
- **Sakila public replay (`scripts/release_eval.py verify-public`):** Passed against pinned
  archive SHA-256; reproduced F1 0.60 on nine key directions (precision 0.4286, recall 1.0,
  four false positives).
- **Valentine Wikidata Musicians (`scripts/release_eval.py valentine`):** On the two
  reference-valid pairs, `joinable` assigned 5/5 correct of 6 annotated (169 candidates; exact
  header baseline 1/1) and `semjoinable` assigned 5/5 correct of 8 annotated (196 candidates;
  exact header baseline 0/0). Micro precision 1.0, recall 0.7143 (10/14), F1 0.8333 vs exact
  header F1 0.1333. Two other pairs (`unionable`, `viewunion`) remain excluded due to dangling
  source names in upstream mappings.
- **Development-only 21-case hard join panel (`scripts/release_eval.py development`):**
  - Baseline raw v1 model at 0.5 (pre-policy, documented in `docs/backend_release_checklist.md`):
    TP 0, FP 9, FN 9, TN 3, F1 0.0 (containment at 0.8: F1 0.5714).
  - After adding serving-only `backend/src/datadna/key_policy.py` (wired into
    `backend/src/datadna/service.py` and `scripts/release_eval.py`): `unrelated` 0/9 accepted
    (9/9 blocked), `low_cardinality` 0/3 accepted (3/3 flagged), `padded_fk` 3/3 accepted
    (3/3 flagged with `key_format_mismatch`, `normalization_required`), `fk` 3/3 accepted,
    `subset_fk` 3/3 accepted (TP 9, FP 0, FN 0, TN 12, F1 1.0 on this dev panel).
  - **Caveat:** `key_policy.py` is an explicit header-stem/format policy (marker stripping and
    `client` → `customer` alias, matching entity stem for numeric keys, unpadded coverage check
    for zero-padded keys), not a retrained model. No fitting, retuning, alias changes, or
    historical report replacement occurred. Require independent key documentation and human
    review before trusting suggested joins.

### Remaining blockers and handoff
- **Docker / Compose:** `docker` CLI is absent on this host; independent Compose config/build/up
  verification remains pending.
- **GitHub Actions CI:** Pending execution on the pushed commit via PR/push to `dev`/`main`.
- **Frontend UI:** `frontend/` contains only `.gitkeep`; Week 1 mock-client/navigation and all
  eight Streamlit pages await partner implementation.
- **Human pilot:** `docs/pilot_protocol.md` and blank `docs/pilot_scoring.csv` are prepared only;
  no participants contacted and no responses collected.
