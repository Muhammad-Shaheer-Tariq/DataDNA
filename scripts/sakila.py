"""Evaluation-only parser for the pinned Oracle dump. Never execute SQL or print records."""

import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import joblib
from datadna.config import load_config
from datadna.evaluation.evaluate import ART, REPORT, baselines, dump, measure
from datadna.evaluation.models import TASKS, classify
from datadna.ingestion.sampler import Dataset
from datadna.joins.features import cardinality, join_features
from datadna.matching.features import columns, pair
from datadna.profiling.embeddings import LocalMiniLM

PIN = "1374949903c68593e809f369b2de754644f9fd53f8cc13006fe47007c5142821"
# Confirm these three relationships in the exact DDL before decoding the key projections.
FK = [
    ("inventory", "film_id", "film"),
    ("rental", "inventory_id", "inventory"),
    ("rental", "customer_id", "customer"),
]


def project(path):
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected Sakila archive revision")
    with ZipFile(path) as z:
        ddl = z.read("sakila-db/sakila-schema.sql").decode()
        for child, col, parent in FK:
            table = ddl.split(f"CREATE TABLE {child} (")[1].split("ENGINE=")[0]
            assert f"FOREIGN KEY ({col}) REFERENCES {parent} ({col})" in table
        sql = z.read("sakila-db/sakila-data.sql").decode()
    for t, count in {
        "film": 1000,
        "customer": 599,
        "inventory": 4581,
        "rental": 16044,
    }.items():
        names = (t + "_id",) + tuple(key for child, key, _ in FK if child == t)
        # Dump has one tuple per line. Read only leading keys, skipping rental_date.
        pattern = {
            "rental": r"\((\d+),'[^']+',(\d+),(\d+),",
            "inventory": r"\((\d+),(\d+),",
        }.get(t, r"\((\d+),")
        rows = []
        for statement in sql.split(f"INSERT INTO {t} VALUES")[1:]:
            for line in statement.split(";\n", 1)[0].strip().splitlines():
                match = re.match(pattern, line.strip())
                if not match:
                    raise ValueError(f"Unexpected layout in {t}")
                rows.append(match.groups())
        assert len(rows) == count
        yield t, Dataset(names, count, tuple(rows))


def main():
    cfg = load_config()
    enc = (
        LocalMiniLM(cfg.repo_root)
        if json.loads((ART / "settings.json").read_text())["embeddings"]
        else None
    )
    models = {t: joblib.load(ART / f"{t}.joblib") for t in TASKS}
    cols = {
        f"{t}.{name}": col
        for t, d in project(Path("data/raw/sakila-eval.zip"))
        for name, col in columns(d, cfg, enc).items()
    }
    classify(models["type_clf"], list(cols.values()))
    cases = [
        (f"{child}.{key}", f"{parent}.{key}", 1, "N:1") for child, key, parent in FK
    ]
    # Distinct entity identity domains, even where their integer ranges intersect.
    for a, b in [
        ("film", "customer"),
        ("inventory", "customer"),
        ("rental", "film"),
        ("rental", "customer"),
        ("inventory", "film"),
        ("rental", "inventory"),
    ]:
        cases.append((f"{a}.{a}_id", f"{b}.{b}_id", 0, "1:1"))
    rows = []
    for left, right, label, truth in cases:
        a, b = cols[left], cols[right]
        if label:
            assert a.values <= b.values
        p = pair(a, b)
        x = join_features(a, b, p, float(models["matcher"].probabilities([p])[0, 1]))
        rows.append(
            {
                "x": x,
                "y": label,
                "ref": left + " -> " + right,
                "truth": truth,
                "card": cardinality(a, b),
                "group": "sakila",
            }
        )
    model = models["join_scorer"]
    out = {
        "sha256": PIN,
        "model": measure("join_scorer", rows, model),
        "baselines": baselines("join_scorer", rows),
        "pairs": [
            [r["ref"], r["y"], float(model.probabilities([r["x"]])[0, 1])] for r in rows
        ],
    }
    dump(REPORT / "sakila.json", out)
    print("Sakila F1", out["model"]["f1"])


if __name__ == "__main__":
    main()
