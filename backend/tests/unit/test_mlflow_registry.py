"""Unit tests for the MLflow registry helper."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest

from datadna.config import AppConfig, MLflowConfig
from datadna.registry.mlflow_registry import configure_mlflow, run_smoke_test


def test_mlflow_helper_uses_temporary_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_mlflow and run_smoke_test log only seed against a temp SQLite DB."""
    monkeypatch.chdir(tmp_path)
    db_path = (tmp_path / "mlflow_test.db").resolve()
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    cfg = AppConfig(
        repo_root=tmp_path,
        seed=123,
        max_rows=200000,
        max_file_mb=50,
        max_files=10,
        mlflow=MLflowConfig(experiment_name="datadna-unit-test"),
        mlflow_tracking_uri=tracking_uri,
    )

    configure_mlflow(cfg)
    assert mlflow.get_tracking_uri() == tracking_uri

    run_id = run_smoke_test(cfg)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)

    assert run.data.params == {"seed": "123"}
    assert run.data.metrics == {}
