"""Validate generated training structure without opening the frozen labels."""

import json
from itertools import combinations

from datadna.config import load_config
from datadna.evaluation import evaluate
from datadna.evaluation.models import TASKS
from datadna.matching.assignment import assign
from datadna.semantic_types.taxonomy import SemanticType
from datadna.synthetic.benchmark import ROLES, main


def test_group_design(tmp_path, monkeypatch):
    import datadna.synthetic.benchmark as bench

    cfg = load_config()
    cfg.repo_root = tmp_path
    cfg.synthetic.entities = 10
    cfg.synthetic.children = 30
    monkeypatch.setattr(bench, "load_config", lambda: cfg)
    main()
    for a, b in combinations(ROLES.values(), 2):
        assert set(a).isdisjoint(b)
    manifest = json.loads((tmp_path / bench.ROOT / "manifest.json").read_text())
    seen = set()
    types = set()
    for s in manifest["scenarios"]:
        f = s["family"]
        seen.add((f, s["difficulty"]))
        if f in ROLES["test"]:
            assert s["split"] == "test"
            continue
        assert s["split"] == (
            "validation" if f in ROLES["calibrate"] + ROLES["validate"] else "train"
        )
        labels = json.loads((tmp_path / s["labels"]).read_text())
        if f in ROLES["type_clf"]:
            types.update(labels["semantic_types"].values())
        assert {j.get("cardinality") for j in labels["joins"]} >= {"1:N", "N:1", "1:1", "N:M"}
        assert any(not j["positive"] and "row_explosion" in j["risks"] for j in labels["joins"])
        for r in labels["matches"] + labels["joins"]:
            assert {r["from"], r["to"]} <= labels["semantic_types"].keys()
        assert any(r["kind"] == "partial" for r in labels["matches"]) == (s["difficulty"] == "hard")
    assert len(seen) == 36
    assert types == set(SemanticType)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path / bench.ROOT)
    monkeypatch.setattr(evaluate, "ART", tmp_path / "artifacts")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "load_config", lambda: cfg)
    reports = evaluate.train()
    assert set(reports) == set(TASKS)
    assert all((evaluate.ART / f"{t}.joblib").exists() for t in TASKS)


def test_assignment():
    assert assign({("a", "x"): 0.9, ("b", "x"): 0.95, ("b", "y"): 0.8}, 0.5) == {
        ("a", "x"),
        ("b", "y"),
    }
