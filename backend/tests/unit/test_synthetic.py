"""Exercise generated artifacts without exposing records."""

import csv
import json
from pathlib import Path

from datadna.config import SyntheticConfig, load_config
from datadna.semantic_types.taxonomy import SemanticType
from datadna.synthetic.generator import generate


def run(root: Path, seed: int = 42) -> Path:
    cfg = load_config(load_env=False)
    cfg.repo_root = root
    cfg.synthetic = SyntheticConfig(entities=12, children=30)
    cfg.seed = seed
    return generate(cfg, Path("benchmark"))


def snapshot(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_repeatability(tmp_path: Path) -> None:
    for folder, seed in (("a", 42), ("b", 42), ("c", 43)):
        run(tmp_path / folder, seed)
    first = snapshot(tmp_path / "a")
    assert first == snapshot(tmp_path / "b")
    changed = snapshot(tmp_path / "c")
    assert any(first[p] != changed[p] for p in first if p.suffix == ".csv")


def test_scenarios(tmp_path: Path) -> None:
    manifest = json.loads(run(tmp_path).read_text())
    splits = {"retail": "train", "education": "validation", "inventory": "test"}
    seen = {}
    types = set()
    for scenario in manifest["scenarios"]:
        family, level = scenario["family"], scenario["difficulty"]
        assert scenario["split"] == splits[family]
        seen[family, level] = scenario["transformations"]
        labels = json.loads((tmp_path / scenario["labels"]).read_text())
        columns = {}
        for table, path in scenario["tables"].items():
            assert not Path(path).is_absolute()
            with (tmp_path / path).open(encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                for h in reader.fieldnames:
                    columns[f"{table}.{h}"] = [r[h] for r in rows]
        semantic = labels["semantic_types"]
        assert semantic.keys() == columns.keys()
        types.update(semantic.values())
        assert {m["kind"] for m in labels["matches"]} >= {"equivalent", "non_match"}
        for pair in labels["matches"]:
            a, b = semantic[pair["from"]], semantic[pair["to"]]
            if pair["kind"] == "equivalent":
                assert a == b
            if pair["kind"] == "partial":
                assert (a, b) == ("city", "address")
        assert any(m["kind"] == "partial" for m in labels["matches"]) == (level == "hard")
        joins = {j["cardinality"]: j for j in labels["joins"]}
        assert set(joins) == {"1:1", "1:N", "N:1", "N:M"}
        for card, j in joins.items():
            left, right = columns[j["from"]], columns[j["to"]]
            assert j["positive"] == (card != "N:M")
            assert "" not in left + right
            if card == "1:1":
                assert len(set(left)) == len(left) == 12
                assert len(set(right)) == len(right)
                assert j["normalization_required"] == (level != "easy")
                assert j["safe_as_is"] == (level == "easy")
                if level == "easy":
                    assert set(left) == set(right)
                else:
                    assert "key_format_mismatch" in j["risks"]
                    assert set(left).isdisjoint(right)
                    assert set(right) < {v.replace("-", "") for v in left}
            elif card == "N:M":
                assert "row_explosion" in j["risks"]
                assert any(left.count(v) > 1 and right.count(v) > 1 for v in set(left))
            else:
                parent, child = (left, right) if card == "1:N" else (right, left)
                assert len(set(parent)) == len(parent) == 12
                assert len(set(child)) < len(child) == 30
                assert set(child) <= set(parent)
        assert sum(v.count("") for v in columns.values()) == seen[family, level]["non_key_nulls"]
    assert types == set(SemanticType)
    assert len(seen) == 9
    for family in splits:
        easy, medium, hard = (seen[family, d] for d in ("easy", "medium", "hard"))
        for key in ("non_key_nulls", "removed_rows"):
            assert easy[key] < medium[key] < hard[key]
        for key in ("distractors", "header_typos", "address_expansions"):
            assert hard[key] > easy[key]
