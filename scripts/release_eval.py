"""Read-only release audit. No fitting, registration, or changes to historical reports."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

import joblib
import numpy as np
import sakila
from datadna.config import load_config
from datadna.evaluation.evaluate import ART, REPORT
from datadna.evaluation.models import TASKS, classify
from datadna.ingestion.reader import read_dataset
from datadna.ingestion.sampler import Dataset
from datadna.joins.features import join_features, risks
from datadna.key_policy import compare, scorer_input
from datadna.matching.assignment import assign
from datadna.matching.features import columns, pair, partial
from datadna.profiling.embeddings import LocalMiniLM

# Exact byte ranges within Zenodo 5084605 Valentine-datasets.zip.
PARTS = {
    "central": (
        600744972,
        "e60968aed411c0a27023b631fb0839d8330b1ebb7cc45c88e6b72c8fd17b9591",
    ),
    "musicians": (
        188837504,
        "12b6a078b96d457054dd9e7919af60294b3cc8fecd7c1609b3b51d380f8692e3",
    ),
}


def cases():
    """Independent ID domains vs repeated references to an actual parent."""
    for n in (40, 100, 200):
        keys = [str(i) for i in range(1, n + 1)]
        fk = keys * 3
        for shift in (0, n // 4, n // 2):
            yield (
                "unrelated",
                False,
                "shipment_id",
                keys,
                "ticket_id",
                [str(i + shift) for i in range(1, n + 1)],
            )
        statuses = [str(i % 4) for i in range(n)]
        yield (
            "low_cardinality",
            False,
            "region_code",
            statuses,
            "priority_code",
            statuses[::-1] * 3,
        )
        yield (
            "padded_fk",
            True,
            "account_id",
            [v.zfill(6) for v in keys],
            "account_ref",
            fk,
        )
        yield "fk", True, "account_id", keys, "account_ref", fk
        yield "subset_fk", True, "account_id", keys, "account_ref", fk[::2]


def stress(cfg, models, encoder):
    stats = {}

    def make(header, vals):
        data = Dataset((header,), len(vals), tuple((v,) for v in vals))
        return columns(data, cfg, encoder)[header]

    for group, truth, h, x, k, y in cases():
        a, b = make(h, x), make(k, y)
        classify(models["type_clf"], [a, b])
        features,key = compare(a, b)
        m = models["matcher"].probabilities([features])[0, 1]
        j = scorer_input(a,b,features,m,key)
        prob = float(models["join_scorer"].probabilities([j])[0, 1])
        raw=join_features(a,b,features,float(m))
        baseline=max(raw["containment_from_to"],raw["containment_to_from"])>=.8
        row = stats.setdefault(
            group,
            {"positive": truth, "count": 0, "accepted": 0, "baseline": 0, "flagged": 0},
        )
        row["count"] += 1
        row["accepted"] += int(not key.blocked and prob >= models["join_scorer"].threshold)
        row["baseline"] += int(baseline)
        row["flagged"] += int(key.padded or bool(risks(a,b,j)))
        row["blocked"]=row.get("blocked",0)+int(key.blocked)
    return stats


def valentine(cfg, models, encoder):
    results = {}
    with TemporaryFile() as stream, TemporaryDirectory() as tmp:
        for part, (offset, digest) in PARTS.items():
            chunk = Path("data/raw/dd-val-" + part).read_bytes()
            if sha256(chunk).hexdigest() != digest:
                raise ValueError("Unexpected archive range")
            stream.seek(offset)
            stream.write(chunk)
        with ZipFile(stream) as z:
            for mode in ("joinable", "semjoinable"):
                prefix = f"Valentine-datasets/Wikidata/Musicians/Musicians_{mode}/musicians_{mode}_"
                tables = []
                for side in ("source", "target"):
                    path = Path(tmp) / f"{side}.csv"
                    path.write_bytes(z.read(prefix + side + ".csv"))
                    tables.append(columns(read_dataset(path, cfg), cfg, encoder))
                a, b = tables
                classify(models["type_clf"], list(a.values()) + list(b.values()))
                refs = list(product(a, b))
                features = [pair(a[i], b[j]) for i, j in refs]
                scores = models["matcher"].probabilities(features)[:, 1]
                selected = assign(
                    {
                        r: p
                        for r, p in zip(refs, scores, strict=True)
                        if not partial(a[r[0]], b[r[1]])
                        and a[r[0]].values
                        and b[r[1]].values
                    },
                    models["matcher"].threshold,
                )
                labels = json.loads(z.read(prefix + "mapping.json"))["matches"]
                truth = {(r["source_column"], r["target_column"]) for r in labels}
                if not truth or not truth <= set(refs) or len(truth) != len(labels):
                    raise ValueError("Invalid public correspondence references")
                exact = {(i, j) for i, j in refs if i.casefold() == j.casefold()}
                results[mode] = {
                    "candidates": len(refs),
                    "truth": len(truth),
                    "assigned": len(selected),
                    "correct": len(truth & selected),
                    "exact": len(exact),
                    "exact_correct": len(truth & exact),
                }
    return results


def verify_public():
    """Verify the saved Sakila evidence once, without writing into the release directory."""
    with TemporaryDirectory() as tmp:
        sakila.REPORT = Path(tmp)
        sakila.main()
        old, new = [
            json.loads((folder / "sakila.json").read_text())
            for folder in (REPORT, Path(tmp))
        ]
        for a, b in zip(old["pairs"], new["pairs"], strict=True):
            assert a[:2] == b[:2] and np.isclose(a[2], b[2], rtol=0, atol=1e-6)
        assert (
            old["sha256"] == new["sha256"] and old["model"]["f1"] == new["model"]["f1"]
        )
        print("Public archive, pair labels, scores and F1 verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["development", "valentine", "verify-public"])
    args = parser.parse_args()
    for line in (REPORT / "freeze.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Release hash mismatch")
    if args.check == "verify-public":
        verify_public()
    else:
        config = load_config()
        fitted = {t: joblib.load(ART / f"{t}.joblib") for t in TASKS}
        fn = stress if args.check == "development" else valentine
        print(json.dumps(fn(config, fitted, LocalMiniLM(config.repo_root)), indent=2))
