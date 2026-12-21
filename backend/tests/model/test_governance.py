"""Gate, rollback, drift and review eligibility checks."""

from types import SimpleNamespace

import pytest

from datadna.feedback.store import Store
from datadna.feedback.validation import validated
from datadna.monitoring.drift import drift
from datadna.retraining.gate import decide, rollback, verdict


def scores():
    return {key: [0.5, 0.7] for key in ("benchmark", "holdout", "easy", "medium", "hard")}


def test_gate():
    assert verdict(scores())[0]
    for key, values in (
        ("hard", [0.5, 0.4]),
        ("benchmark", [0.5, 0.5]),
        ("holdout", [0.5, 0.5]),
        ("medium", [0.1, float("nan")]),
    ):
        assert not verdict({**scores(), key: values})[0]
    assert not verdict({})[0]


def test_rollback():
    class Registry:
        aliases = {"champion": "1", "challenger": "2"}

        def set_registered_model_alias(self, name, alias, version):
            self.aliases[alias] = version

        def get_model_version_by_alias(self, name, alias):
            return SimpleNamespace(version=self.aliases[alias])

        def set_model_version_tag(self, *args):
            pass

        def delete_registered_model_alias(self, name, alias):
            self.aliases.pop(alias)

    client = Registry()
    assert decide(client, "demo", "1", "2", scores())["promoted"]
    assert client.aliases["champion"] == "2"
    assert rollback("demo", client) == "1"
    assert client.aliases["champion"] == "1"


def test_votes(tmp_path):
    store = Store(tmp_path / "test.db")
    store.remember([("abc", "match", {"a": 0.8}, "1")])

    def vote(user, d):
        store.record(
            SimpleNamespace(
                suggestion_id="abc", suggestion_type="match", reviewer_id=user, decision=d
            )
        )

    def labels():
        return list(validated(store.path, "match", "1", ["a"]))

    vote("a", "unsure")
    vote("simulated-demo", "accept")
    assert not labels()
    vote("a", "reject")
    assert labels()[0]["y"] == 0
    vote("b", "accept")
    assert not labels()
    assert store.summary()["total"] == 3
    with pytest.raises(ValueError):
        vote(" ", "accept")


def test_drift():
    x = [{"score": 0.1}] * 50
    assert drift(x, [])["status"] == "not_available"
    assert drift(x, x)["status"] == "stable"
    assert drift(x, [{"score": 0.9}] * 50)["drifted_features"] == 1


def test_mlflow_alias_roundtrip(tmp_path):
    """Exercise actual alias persistence without touching the serving registry."""
    from mlflow import MlflowClient

    from datadna.retraining.gate import decide

    registry = MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/registry.db")
    name = "alias_check"
    registry.create_registered_model(name)
    for role in ("champion", "challenger"):
        version = registry.create_model_version(name, source=tmp_path.as_uri())
        registry.set_registered_model_alias(name, role, version.version)
    assert decide(registry, name, "1", "2", scores())["promoted"]
    assert str(registry.get_model_version_by_alias(name, "champion").version) == "2"
    rollback(name, registry)
    assert str(registry.get_model_version_by_alias(name, "champion").version) == "1"


def test_trigger():
    from datadna.retraining.trigger import ready

    reviews = [{"y": i % 2} for i in range(10)]
    assert not ready(reviews)
    assert ready(reviews, drifted=True)
    assert ready(reviews * 2)
    assert not ready([{"y": 1}] * 25)
