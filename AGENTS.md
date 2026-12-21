# AGENTS.md

Project: DataDNA (final year ML + MLOps project).

Before doing anything, open and read `CLAUDE.md` in the repository root in full. It holds the architecture,
folder structure, API contract and plan. If something is not covered there, ask; do not guess.

Hard rules:
- Backend owner works everywhere except `frontend/`. Frontend owner works only in `frontend/`.
- The frontend talks to the backend only through the HTTP contract (CLAUDE.md section 7).
- Do not change `contracts/` without agreement from both partners.
- Do not edit `CLAUDE.md` unless the backend owner asks.
- Do only the step you were asked for, then stop and report.
- Do not commit or push unless asked. Never commit data, models, `.env` or secrets.
- Never invent metrics or results.
