"""Fail closed on missing evidence, slice regression or ties."""

import math

from mlflow import MlflowClient


def verdict(scores):
    if not {"benchmark", "holdout", "easy", "medium", "hard"} <= scores.keys():
        return False, "missing required evidence"
    if any(
        len(v) != 2 or not all(math.isfinite(x) and 0 <= x <= 1 for x in v) for v in scores.values()
    ):
        return False, "invalid metrics"
    for name, (old, new) in scores.items():
        if new < old:
            return False, f"regression on {name}"
    if any(scores[k][1] <= scores[k][0] for k in ("benchmark", "holdout")):
        return False, "no strict gain on both benchmark and feedback holdout"
    return True, "strict gains and no slice regression"


def decide(client, name, incumbent, challenger, scores, *, allow_promotion=True):
    passed, reason = verdict(scores)
    if str(client.get_model_version_by_alias(name, "champion").version) != str(incumbent):
        raise ValueError("Stale champion")
    if str(client.get_model_version_by_alias(name, "challenger").version) != str(challenger):
        raise ValueError("Stale challenger")
    if passed and not allow_promotion:
        passed, reason = False, "simulation only"
    if passed:
        client.set_registered_model_alias(name, "previous", incumbent)
        client.set_registered_model_alias(name, "champion", challenger)
    client.set_model_version_tag(name, challenger, "decision", "promoted" if passed else "archived")
    client.set_model_version_tag(name, challenger, "reason", reason)
    client.delete_registered_model_alias(name, "challenger")
    return {"promoted": passed, "reason": reason, "scores": scores}


def rollback(name, client=None):
    client = client or MlflowClient()
    previous = client.get_model_version_by_alias(name, "previous")
    current = client.get_model_version_by_alias(name, "champion")
    client.set_registered_model_alias(name, "champion", previous.version)
    client.set_model_version_tag(name, current.version, "decision", "rolled_back")
    return previous.version
