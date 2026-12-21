"""Track immutable joblib artifacts and resolve aliases through local MLflow."""

import json

import joblib
import mlflow
from mlflow import MlflowClient

from datadna.evaluation.evaluate import ART, REPORT, dump
from datadna.evaluation.models import TASKS
from datadna.registry.mlflow_registry import configure_mlflow


def register(task, path, metrics, role="challenger"):
    cfg = configure_mlflow()
    client = MlflowClient()
    name = "datadna_" + task
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name)
    with mlflow.start_run(run_name=task) as run:
        mlflow.log_params(
            {"seed": cfg.seed, "task": task, **json.loads((ART / "settings.json").read_text())}
        )
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(path), "model")
        mlflow.log_artifact(str(ART / f"{task}.json"))
        version = client.create_model_version(
            name, mlflow.get_artifact_uri("model"), run.info.run_id
        )
        existing = client.get_registered_model(name).aliases
        alias = "champion" if "champion" not in existing else role
        client.set_registered_model_alias(name, alias, version.version)
        return {"version": str(version.version), "run": run.info.run_id, "alias": alias}


def publish():
    record = {}
    for task in TASKS:
        meta = json.loads((ART / f"{task}.json").read_text())
        record[task] = register(task, ART / f"{task}.joblib", meta["scores"][meta["choice"]])
    dump(REPORT / "runs.json", record)
    print(record)


def resolve(task, alias="champion"):
    client = MlflowClient()
    v = client.get_model_version_by_alias("datadna_" + task, alias)
    run = client.get_run(v.run_id)
    path = client.download_artifacts(v.run_id, f"model/{task}.joblib")
    return joblib.load(path), v, run
