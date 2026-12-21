"""No registry, weights or network required. Train on disjoint synthetic families."""

from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path

import joblib
from api.main import create_app
from fastapi.testclient import TestClient

from datadna.evaluation import evaluate
from datadna.evaluation.models import TASKS
from datadna.service import Service
from datadna.synthetic import benchmark


def test_end_to_end(tmp_path, monkeypatch):
    root = Path.cwd()

    def factory(cfg):
        cfg.data.feedback = str(tmp_path / "reviews")
        cfg.synthetic.entities = 20
        cfg.synthetic.children = 60
        cfg.max_file_mb = 1
        with monkeypatch.context() as patch:
            patch.setattr(benchmark, "ROOT", tmp_path / "grouped")
            patch.setattr(benchmark, "load_config", lambda: cfg)
            patch.setattr(evaluate, "ROOT", benchmark.ROOT)
            patch.setattr(evaluate, "ART", tmp_path / "release")
            benchmark.main()
            evaluate.train()
            models = {t: joblib.load(evaluate.ART / f"{t}.joblib") for t in TASKS}
        info = [
            dict(
                name=t, version="test", alias="production", trained_at=datetime.now(UTC), metrics={}
            )
            for t in TASKS
        ]
        return Service(cfg, models, info)

    with TestClient(create_app(factory)) as client:
        run_path(str(root / "scripts/demo.py"))["demo"](client)
        tests = [
            (client.post("/match", json={"dataset_ids": ["one"]}), 422),
            (client.post("/profile", json={"dataset_ids": ["absent"]}), 404),
            (client.post("/datasets", files={"files": ("a.csv", b"x,x")}), 400),
            (client.post("/datasets", files={"files": ("a.csv", b"x" * 1048577)}), 413),
            (
                client.post(
                    "/feedback",
                    json=dict(
                        suggestion_id="bad",
                        suggestion_type="match",
                        decision="reject",
                        reviewer_id="test",
                    ),
                ),
                422,
            ),
        ]
        for response, code in tests:
            assert response.status_code == code and set(response.json()["error"]) == {
                "code",
                "message",
            }
        assert len(client.get("/datasets").json()["datasets"]) == 3


def test_missing_registry():
    with TestClient(create_app(lambda cfg: None)) as client:
        assert not client.get("/health").json()["models_loaded"]
        assert client.get("/model-info").status_code == 503
