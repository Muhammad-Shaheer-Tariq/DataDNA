"""Offline registry and loopback checks. Writes only to temporary SQLite copies."""

import json
import socket
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

import httpx
import uvicorn
from api.main import create_app
from datadna.config import load_config
from datadna.feedback.store import Store
from datadna.registry.release import resolve
from datadna.service import load_service
from demo import demo


def main():
    cfg = load_config()
    print("Source registry", cfg.mlflow_tracking_uri)
    assert cfg.mlflow_tracking_uri == f"sqlite:///{Path('mlflow.db').resolve()}"
    expected = json.loads(Path("reports/mvp/runs.json").read_text())
    with TemporaryDirectory() as tmp, socket.socket() as sock:
        target = Path(tmp) / "tracking.db"
        with (
            closing(sqlite3.connect("file:mlflow.db?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as dst,
        ):
            src.backup(dst)
        cfg.mlflow_tracking_uri = f"sqlite:///{target}"
        cfg.data.feedback = tmp
        svc = load_service(cfg)
        for task, record in expected.items():
            _, v, run = resolve(task)
            assert (
                str(v.version) == record["version"] and run.info.run_id == record["run"]
            )
            from mlflow import MlflowClient

            for item in (f"model/{task}.joblib", f"{task}.json"):
                logged = Path(MlflowClient().download_artifacts(v.run_id, item))
                assert (
                    logged.read_bytes()
                    == (Path("models/release") / logged.name).read_bytes()
                )
            print(task, v.run_id, "verified")
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(create_app(lambda _: svc), log_level="warning")
        )
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            deadline = monotonic() + 30
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("Uvicorn startup failed")
                sleep(0.05)
            with httpx.Client(base_url=url, timeout=120, trust_env=False) as client:
                demo(client)
                bad = client.post("/match", json={"dataset_ids": ["one"]})
                assert bad.status_code == 422 and set(bad.json()["error"]) == {
                    "code",
                    "message",
                }
                print(bad.status_code, bad.json())
        finally:
            server.should_exit = True
            thread.join()
        summary = Store(Path(tmp) / "reviews.db").summary()
        assert summary["total"] == summary["accept"] == 2
        print("Reopened isolated votes", summary)


if __name__ == "__main__":
    main()
