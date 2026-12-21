Read AGENTS.md and then all of CLAUDE.md before doing anything.

TASK: Step 1, create the frontend skeleton. I am the frontend owner. Work ONLY inside `frontend/`.
Do not modify any file outside it.

Create exactly this structure:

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

Rules:
1. requirements.txt: streamlit, requests, pandas, networkx, pyvis, python-dotenv, pytest.
2. .env.example: DATADNA_USE_MOCK=true, DATADNA_API_URL=http://localhost:8000, DATADNA_MOCKS_DIR=../contracts/mocks
3. services/: implement mock_client.py and client_factory.py as in CLAUDE.md section 8. api_client.py gets the
   same method signatures, each raising NotImplementedError for now. Resolve a relative mocks path against the
   `frontend/` folder, not the current working directory.
4. app.py: st.navigation with the eight views. Each view shows its title and a short "coming soon" line.
   Show the MOCK DATA banner when mock mode is on.
5. tests/test_mock_client.py: every mock client method returns data. test_views_smoke.py: app starts without
   errors (streamlit.testing AppTest).
6. PROGRESS.md: what is done and what is next. README.md: how to run.
7. Create a virtual environment in frontend/.venv, install the requirements, run the tests and report the result.
8. Do not commit or push.
