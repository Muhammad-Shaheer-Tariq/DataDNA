# DataDNA backend review · 22 December 2026

**Release blocked.** Branch `feat/backend-schemas`, HEAD `57b6bb3354ce67e1cb3cf36889c2cc98cb11ccfc`.
The working tree was dirty before verification and remains dirty. This evidence is for the local
candidate including uncommitted files. The most serious defect is false joins on unrelated keys.
Do not enable automatic joins or promote a model based on this check.

## Walkthrough

Run from the project root on Linux with the existing Python 3.11 environment. Use
`export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 DVC_NO_ANALYTICS=1`.
The local reports and ignored files referenced below exist in the review workspace only.

| Tool | What DataDNA uses it for | Exact command or UI path | Expected output | Verification |
|---|---|---|---|---|
| Git | Identify reviewed source and whitespace | `git status -sb`, `git rev-parse HEAD`, `git --no-pager diff --check` | Branch, SHA, no diff errors | PASS, dirty tree above |
| uv | Resolve locked extras without relocking | `uv run --project backend --locked --extra dev python scripts/tasks.py features-smoke` | 27 starter CSVs and 132 columns | PASS without MiniLM |
| Ruff | Backend and script lint | `uv run --project backend --locked --extra dev ruff check backend scripts` | All checks passed | PASS |
| pytest | Unit, API, development panel and gate checks | `uv run --project backend --locked --extra dev pytest backend/tests` | All tests pass | PASS, 84 in 10.06 s, one Starlette TestClient deprecation warning |
| CPU MiniLM | Local header and approved smoke value encoding | `HF_HUB_OFFLINE=1 uv run --offline --project backend --locked --extra embeddings python scripts/tasks.py minilm-smoke` | Local MiniLM true | PASS, 27 tables and 132 columns |
| DVC | Compare local tracked outputs and stage inputs | `export PATH="$PWD/backend/.venv/bin:$PATH"` then `dvc status`, `dvc repro --dry train`, `dvc repro --dry --single-item evaluate` | Up to date, unchanged stages skipped | PASS. Evaluation frozen, its dependencies checked separately below. No rebuild |
| MLflow | Inspect release metadata and registry | `uv run --project backend --locked python scripts/tasks.py mlflow-ui` then Experiments → datadna → run → Metrics / Artifacts. Models → datadna_matcher → Aliases | Three champion v1 entries | PASS via local database snapshot and client. UI not launched |
| FastAPI / Uvicorn | Live HTTP, registered models, isolated uploads | `PYTHONPATH=backend HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 uv run --offline --project backend --locked --extra dev --extra embeddings python scripts/release_api.py` | Real predictions and invalid request envelope | PASS, 3 uploads, 11 matches, 10 joins, 4 clusters |
| SQLite feedback | Verify two votes survive server shutdown | Same release_api.py command. Inspect final “Reopened isolated votes” line | Two accepts in fresh connection | PASS. Temp DB only |
| Development joins | Check difficult cases without fitting | `backend/.venv/bin/python scripts/release_eval.py development` | Five case groups | PASS execution, BLOCKED quality |
| External matching | Independent published correspondences | `backend/.venv/bin/python scripts/release_eval.py valentine` | Counts per validated scenario | PASS for two pairs |
| Sakila | Audit public report once against frozen artifacts | `backend/.venv/bin/python scripts/release_eval.py verify-public` | Same archive, nine directions and scores | PASS in temporary report directory |
| Docker / Compose | Build lightweight demo environment | `docker compose -p datadna-review config --quiet` then `docker compose -p datadna-review build backend` | Valid configuration and image | BLOCKED. No Docker CLI, Compose or daemon socket. YAML parsing alone is insufficient |
| GitHub Actions | PR gate | [Actions](https://github.com/Muhammad-Shaheer-Tariq/DataDNA/actions) → CI → backend-checks | Green run matching pushed SHA | NOT RUN. [Exact SHA query](https://api.github.com/repos/Muhammad-Shaheer-Tariq/DataDNA/actions/runs?head_sha=57b6bb3354ce67e1cb3cf36889c2cc98cb11ccfc) returned no runs |

The HTTP script copies the registry with SQLite backup, uses a fresh feedback path and an OS-assigned
loopback port, and stops only its Uvicorn instance. It checked health, versions, list/upload, profile,
match, joins, submitted simulated votes, summary, reviewed export and monitoring (`drift_detected`).
POST /match with one ID returned 422 and `{"error":{"code":"invalid_request","message":"Invalid request"}}`.
For a manual session use the [README](../README.md) server command and /docs. The ordinary demo writes
to the serving database. Prefer the isolated script above for reviews.

## Registry and evidence chain

Actual MLflow tracking URI `sqlite:////home/m-s-q/Documents/DataDNA/DataDNA/mlflow.db`.
Experiments are `Default` (ID 0, no runs) and `datadna` (ID 1, eight runs). Only the three
champion aliases exist. API alias production maps to champion. Seed 42, CPU MiniLM headers, transit
calibration, **synthetic validation on education and utility** for every row below except the
explicitly identified gate and smoke runs. No public scores were logged as development metrics.

| Registered name and alias | Run ID and model | Fit families | Logged validation metrics |
|---|---|---|---|
| datadna_type_clf@champion v1 | b1429d7c4d324e49b1835abcb0091901 · forest | retail, library, hotel | n=82, accuracy .963415, macro-F1 .930736, ECE .029689, Brier .073061, abstention 0 |
| datadna_matcher@champion v1 | e8e8753a9782489899404c9de034943d · logistic | sports, clinic | n=367, precision/recall/F1/PR-AUC/AP/P@3/recall@truth/MRR 1, ECE .006490, Brier .001072, partial 2/2 |
| datadna_join_scorer@champion v1 | d6916b63e31947c898dc45879c38474e · logistic | music, lab | n=48, precision/recall/F1/PR-AUC/AP/P@3/recall@truth/MRR and labelled cardinality accuracy 1, false@3 0, ECE .051236, Brier .005075 |

**Baseline provenance.** There are no dedicated baseline runs or aliases. Open the parent run's
Artifacts → task JSON → baselines or scores. The release script verified the logged JSON and
joblib bytes against models/release for each champion. Values below are validation metrics from
those JSONs. The matcher logger also wrote a generic false_at_3 of 0, not a public join result.

| Parent run in datadna | Task and dataset | Baselines and alternatives |
|---|---|---|
| b1429d7c4d324e49b1835abcb0091901 | Type, synthetic validation | Header/regex accuracy .63415 and macro-F1 .53387. Logistic accuracy .90244 and macro-F1 .86880 |
| e8e8753a9782489899404c9de034943d | Matching, synthetic validation | F1 exact .30000, fuzzy .52174, value .86667, embedding .41860, forest 1. Ablations without embedding 1, without name 1, without values .80952 |
| d6916b63e31947c898dc45879c38474e | Join, synthetic validation | Containment at .8 precision .61538, recall .66667, F1 .64000, PR-AUC .72436. Forest F1 1 |

Other datadna runs have no serving alias. Smoke runs b7a3b1b5d6a2479cafc498e5d5fd74f4 and
995e02e5caef407f854df1b549d87209 have no task scores or dataset split. Matcher v2
669e7ce4b6b6469789e0208b65fd1eed was interrupted at the gate. Matcher v3
8163ea1e6fdc4b73a25cc6b0b2a8f35d and join v2 93f921f3430a44ff90dcf36f016bc0a7 were archived.
Each logged benchmark_f1 and holdout_f1 of 1 on the frozen development snapshot and simulated
subscription holdout. Ties do not qualify. No pilot feedback or real participant data was used.

Run `sha256sum --check reports/mvp/freeze.sha256` (six OK) and compare
[runs.json](../reports/mvp/runs.json) to the aliases above. In [dvc.lock](../dvc.lock), generation
output and both training and evaluation inputs share `08d81d4a5020e5e1a0fbde7a33f7db64.dir`.
Training output and evaluation model input share `b0b738b92ace2dc2cb1b58f2e4caccd4.dir`.
`md5sum reports/mvp/test.json` matched the locked evaluation output
`b091da1481248efaa413c9142ba615e5`. Do not unfreeze, register or promote during an audit.

## Separate evaluation panels

- **Frozen synthetic test** · [inventory and rail](../reports/mvp/test.json). Type macro-F1
  1.0 on 85 observations from ten classes, equivalent match F1 1.0 on 390 pairs, join F1 1.0
  on 48 directions. Historical metrics, no refitting or fresh test selection.
- **Oracle Sakila public sample** · [nine key directions](../reports/mvp/sakila.json).
  Archive SHA-256 `1374949903c68593e809f369b2de754644f9fd53f8cc13006fe47007c5142821`.
  Release verification recomputed the existing panel once with hash-checked v1 weights and checked
  every direction, label and score within absolute tolerance 1e-6. Precision .4286, recall 1,
  F1 .60 versus containment .50. Four false links. The original report carries the dataset digest
  but no run ID. The separate replay establishes reproducibility with the three verified champs.
- **External Valentine Wikidata Musicians** · [licence, source and exclusions](data_sheet.md#release-audit-addendum--2026-12-22).
  Frozen assignment at .5 with partial cases excluded from equivalences. Joinable gave 5 correct
  of 5 predicted and 6 annotated across 169 candidates. Semjoinable gave 5 correct of 5 predicted
  and 8 annotated across 196 candidates. Micro precision 1, recall .7143, F1 .8333
  (10/10 predicted, 14 annotated). Identical case-folded headers recovered 1/14 with one
  prediction, F1 .1333. These are two related tasks, not independent population estimates.
  Exact range digests are pinned in [release_eval.py](../scripts/release_eval.py).
  To fetch only the required pieces in a fresh workspace, run the commands below once.

```sh
url=https://zenodo.org/records/5084605/files/Valentine-datasets.zip
mkdir -p data/raw
curl -fsSL -r 600744972-602150346 --max-filesize 1405375 "$url" -o data/raw/dd-val-central
curl -fsSL -r 188837504-191322964 --max-filesize 2485461 "$url" -o data/raw/dd-val-musicians
```

### Development only · hard joins

The 21 deterministic cases vary numeric range size (40, 100, 200) and overlap. A positive means
a real relationship even when conversion is required. Compare the existing model threshold .5
with maximum directional containment at .8. This diagnostic is separate from the frozen gate.

| Case | Truth | Model positive | Baseline positive | Any model risk flag |
|---|---|---:|---:|---:|
| Unrelated shipment/ticket IDs, 50%, 75% or 100% overlap | Negative | 9/9 | 3/9 | 0/9 |
| Four coinciding status codes | Negative | 0/3 | 3/3 | 3/3 |
| Six-digit padded parent keys | Positive after normalization | 0/3 | 0/3 | 0/3 |
| Genuine parent to repeated FK | Positive | 0/3 | 3/3 | 0/3 |
| Genuine FK with partial coverage | Positive | 0/3 | 3/3 | 0/3 |

Model TP 0, FP 9, FN 9, TN 3, F1 0. Containment F1 .5714 (6 TP, 6 FP, 3 FN).
The model overcalls overlapping unique serial numbers and misses repeated numeric references.
Current compacting removes separators but preserves zeros, so it misses a padding-only mismatch.
Treat this as a release risk. Verify key semantics independently and require review. Do not pick
a new threshold from Sakila or the frozen test. No scorer changes were made.

## Packaging and manual sign-off

- **Docker unverified.** On a machine with Compose v2 and port 8000 free, choose an unused project
  name. The Compose file builds an isolated lightweight, non-embedding demo release at first start.
  It does not serve the host v1 artifacts. Run the two Compose commands in the tool table, then
  `docker compose -p datadna-review up -d backend`. Wait for models_loaded at
  `curl -fsS http://127.0.0.1:8000/health`. Run `backend/.venv/bin/python scripts/demo.py`.
  Send `curl -i -H 'Content-Type: application/json' -d '{"dataset_ids":["one"]}' http://127.0.0.1:8000/match`
  and verify the 422 envelope. Run `docker compose -p datadna-review restart backend`, wait
  for health, and check `curl -fsS http://127.0.0.1:8000/feedback/summary` for two accepts.
  Finally run `docker compose -p datadna-review down` only for that newly started project.
- **Frontend unverified.** The open-PR lookup returned no PRs. Only frontend/.gitkeep is present.
  When the partner checkout arrives, run the three [Streamlit commands](../README.md#streamlit-handoff).
  Verify all eight pages and the banner in mock mode. Stop Streamlit, launch
  `PYTHONPATH=backend HF_HUB_OFFLINE=1 uv run --offline --project backend --locked --extra embeddings python -m uvicorn api.main:app --app-dir backend --host 127.0.0.1 --port 8000`
  in a disposable review workspace with the registry provisioned. Switch only the documented client
  variables to live mode and verify the banner disappears. Upload the three sample CSVs, select
  two, inspect profile confidence, partial matches, cardinality and risks. Submit accept, reject and
  unsure with a simulated reviewer. Refresh, verify the summary, check the graph threshold, download
  DNA JSON and compare relationship status and model versions. Check monitoring and an invalid file.
  Record both SHAs and outcomes before marking Week 1 passed.
- **Pilot not run.** Review the [protocol](pilot_protocol.md) and [blank sheet](pilot_scoring.csv)
  with the supervisor before inviting anyone. Do not put completed sheets in Git.

## Review inventory

| Item | Disposition | Reason |
|---|---|---|
| dvc.yaml, dvc.lock, params.yaml and backend/uv.lock | KEEP | Reproduction inputs and artifact fingerprints. Preserve the frozen evaluation flag. |
| contracts/sample_data/*.csv and .env.example | KEEP | Existing public fixtures and variable template. Never replace with uploads or private credentials. |
| scripts/release_api.py, scripts/release_eval.py, scripts/measure_local.py | KEEP | Isolated HTTP verification, release diagnostics and Linux timing respectively. |
| docs/pilot_scoring.csv | KEEP | Blank form only. |
| PROMPT_1_BACKEND.md, PROMPT_2_FRONTEND.md | REVIEW | Historical setup prompts may be confused with current instructions. |
| backend/src/datadna placeholder modules | REVIEW | Actual inference uses service.py, evaluation and matching modules. Check before removing stubs. |
| httpx dev and Starlette TestClient | REVIEW | Current tests pass with a deprecation warning. Check compatibility before migrating the test transport. |
| torch, transformers, sentence-transformers | KEEP | Optional pinned local CPU path. The dev-only check does not need the extra. |
| data/, models/, reports/, mlruns/, mlartifacts/, database sidecars, .dvc/cache/, backend/.venv | GENERATED | Local datasets, votes, weights, run evidence and caches stay outside Git. Retain for the review. |

`git ls-files -- data models reports mlruns` returned only .gitkeep files. The only tracked input
CSVs were the three contract fixtures. Ignore probes covered data, weights, virtual environments,
MLflow, dotenv variants, SQLite sidecars, SSH key names, certificate files and Streamlit secrets.
Patterns cannot detect an arbitrary token embedded in source. Inspect the staged diff manually.

## GitHub handoff · owner actions only

The [workflow](../.github/workflows/ci.yml) targets PRs to dev/main and pushes there. It runs
locked dev sync, Ruff, pytest (including temporary smoke training and API tests), the lightweight
feature smoke, Compose validation and image build. It does not run container HTTP checks, real MiniLM,
private artifact verification, DVC replay, external evaluation, frontend integration or a human pilot.
A branch push by itself does not trigger this workflow. The commands below have **not** been executed.
Review inherited edits as well as this pass before staging. Stop if the branch has changed.

```sh
git status -sb
git branch --show-current
git diff --check
git add -- .github/workflows/ci.yml .gitignore CLAUDE.md README.md dvc.yaml \
  docs/architecture.md docs/data_sheet.md docs/demo.md docs/experiments.md \
  docs/model_cards/release-1.md docs/backend_release_checklist.md \
  docs/pilot_protocol.md docs/pilot_scoring.csv scripts/measure_local.py \
  scripts/release_api.py scripts/release_eval.py backend/tests/model/test_release_panel.py
git diff --cached --check
git diff --cached --stat
git --no-pager diff --cached
git commit -m "test: verify backend release and document evaluation limits"
git push -u origin feat/backend-schemas
git rev-parse HEAD
```

Open [compare into dev](https://github.com/Muhammad-Shaheer-Tariq/DataDNA/compare/dev...feat/backend-schemas?expand=1).
Confirm base dev and head feat/backend-schemas. Create a draft PR or update the existing PR on that
head. Link this checklist, flag the hard-join failures and list outstanding Docker, UI and pilot checks.
On the PR Checks tab confirm CI → backend-checks ran on the new revision. Save the run URL and
status. Do not merge as part of this review.
