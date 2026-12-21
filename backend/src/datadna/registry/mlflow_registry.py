"""Manage MLflow runs, model versions, and champion/challenger aliases."""

from __future__ import annotations

import mlflow

from datadna.config import AppConfig, load_config


def configure_mlflow(config: AppConfig | None = None) -> AppConfig:
    """Set the MLflow tracking URI and active experiment from configuration."""
    cfg = config or load_config()
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    return cfg


def run_smoke_test(config: AppConfig | None = None) -> str:
    """Run a minimal MLflow smoke run that logs only the configured seed parameter."""
    cfg = configure_mlflow(config)
    with mlflow.start_run(run_name="smoke") as run:
        mlflow.log_param("seed", cfg.seed)
        return run.info.run_id
