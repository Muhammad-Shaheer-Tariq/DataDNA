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
