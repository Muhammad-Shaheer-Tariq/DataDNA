"""Generate task-specific matrices only for the requested family partition."""

import json
import time
from pathlib import Path

import joblib
import numpy as np

from datadna.config import load_config
from datadna.evaluation.metrics import binary, classification
from datadna.evaluation.models import TASKS, classify, fit
from datadna.ingestion.reader import read_dataset
from datadna.joins.features import cardinality, join_features
from datadna.matching.features import columns, pair, partial
from datadna.profiling.embeddings import LocalMiniLM
from datadna.synthetic.benchmark import ROLES, ROOT

ART = Path("models/release")
REPORT = Path("reports/mvp")


def dump(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


def matrices(role, models, encoder=None):
    cfg = load_config()
    result = {t: [] for t in TASKS}
    for s in json.loads((ROOT / "manifest.json").read_text())["scenarios"]:
        if s["family"] not in ROLES[role]:
            continue
        labels = json.loads(Path(s["labels"]).read_text())
        group = s["family"] + "/" + s["difficulty"]
        cols = {
            f"{t}.{k}": c
            for t, path in s["tables"].items()
            for k, c in columns(read_dataset(Path(path), cfg), cfg, encoder).items()
        }
        for ref, c in cols.items():
            result["type_clf"].append(
                dict(x=c.features, y=labels["semantic_types"][ref], ref=ref, group=group)
            )
        if "type_clf" not in models:
            continue
        classify(models["type_clf"], list(cols.values()))
        for task, key in [("matcher", "matches"), ("join_scorer", "joins")]:
            if task == "join_scorer" and "matcher" not in models:
                continue
            for r in labels[key]:
                a, b = cols[r["from"]], cols[r["to"]]
                x = pair(a, b)
                extra = {}
                if task == "matcher":
                    target = r["kind"] == "equivalent"
                    extra = {"partial": partial(a, b), "is_partial": r["kind"] == "partial"}
                else:
                    target = r["positive"]
                    prob = models["matcher"].probabilities([x])[0, 1]
                    x = join_features(a, b, x, float(prob))
                    extra = {"card": cardinality(a, b), "truth": r.get("cardinality")}
                result[task].append(
                    dict(group=group, ref=r["from"] + " -> " + r["to"], x=x, y=int(target), **extra)
                )
    return result


def measure(task, rows, model):
    p = model.probabilities([r["x"] for r in rows])
    if task == "type_clf":
        classes = model.estimator.classes_
        pred = classes[p.argmax(axis=1)]
        out = classification(rows, pred, p, classes, model.threshold)
    else:
        pred = p[:, 1] >= model.threshold
        out = binary(rows, p[:, 1], model.threshold)
        if task == "join_scorer":
            out["cardinality_accuracy"] = float(
                np.mean([r["card"] == r["truth"] for r in rows if r.get("truth")])
            )
        if task == "matcher":
            out["partial_hits"] = sum(r["partial"] and r["is_partial"] for r in rows)
            out["partial_total"] = sum(r["is_partial"] for r in rows)
    out["count"] = len(rows)
    out["errors"] = [
        (r["group"], r["ref"], r["y"], str(v))
        for r, v in zip(rows, pred, strict=True)
        if v != r["y"]
    ][:5]
    return out


def baselines(task, rows):
    if task == "type_clf":
        return {"header_regex": classification(rows, [r["x"]["rule"] for r in rows])}
    if task == "matcher":
        return {
            k: binary(rows, [r["x"][k] for r in rows], t)
            for k, t in [("exact", 1), ("name", 0.7), ("value", 0.5), ("embedding", 0.6)]
        }
    return {
        "containment": binary(
            rows,
            [max(r["x"]["containment_from_to"], r["x"]["containment_to_from"]) for r in rows],
            0.8,
        )
    }


def ablate(rows, keys):
    return [dict(r, x={k: v for k, v in r["x"].items() if k not in keys}) for r in rows]


def train(use_encoder=False):
    cfg = load_config()
    ART.mkdir(exist_ok=True, parents=True)
    encoder = LocalMiniLM(cfg.repo_root) if use_encoder else None
    models = {}
    reports = {}
    for task in TASKS:
        enc = encoder if task != "type_clf" else None
        train_rows = matrices(task, models, enc)[task]
        cal = matrices("calibrate", models, enc)[task]
        valid = matrices("validate", models, enc)[task]
        candidates = {}
        scores = {}
        for tree in (False, True):
            key = "forest" if tree else "logistic"
            model = fit(train_rows, cfg.seed, tree)
            model.calibrate(cal, task != "type_clf")
            candidates[key] = model
            scores[key] = measure(task, valid, model)
        metric = "macro_f1" if task == "type_clf" else "f1"
        chosen = max(candidates, key=lambda k: scores[k][metric])
        model = models[task] = candidates[chosen]
        if task == "matcher":
            for name, keys in {
                "no_embedding": ["embedding", "has_embedding"],
                "no_name": ["name", "exact"],
                "no_values": ["minhash", "gram", "compact", "value", "distinct_gap", "length_gap"],
            }.items():
                alt = fit(ablate(train_rows, keys), cfg.seed, chosen == "forest")
                alt.calibrate(ablate(cal, keys), True)
                scores[name] = measure(task, ablate(valid, keys), alt)
                joblib.dump(alt, ART / f"{name}.joblib")
        reports[task] = {
            "choice": chosen,
            "threshold": model.threshold,
            "temperature": model.temperature,
            "training": ROLES[task],
            "validation": ROLES["validate"],
            "calibration": ROLES["calibrate"],
            "scores": scores,
            "baselines": baselines(task, valid),
        }
        joblib.dump(model, ART / f"{task}.joblib")
        dump(ART / f"{task}.json", reports[task])
        if task != "type_clf":
            dump(ART / f"{task}_reference.json", train_rows)
    dump(ART / "settings.json", {"seed": cfg.seed, "embeddings": use_encoder})
    return reports


def frozen_test():
    start = time.perf_counter()
    models = {t: joblib.load(ART / f"{t}.joblib") for t in TASKS}
    encoder = (
        LocalMiniLM(Path.cwd())
        if json.loads((ART / "settings.json").read_text())["embeddings"]
        else None
    )
    matrices_test = matrices("test", models, encoder)
    results = {}
    for t, rows in matrices_test.items():
        out = {"model": measure(t, rows, models[t]), "baselines": baselines(t, rows)}
        for d in ("easy", "medium", "hard"):
            out[d] = measure(t, [r for r in rows if r["group"].endswith(d)], models[t])
        if t == "matcher":
            for k in ("no_embedding", "no_name", "no_values"):
                alt = joblib.load(ART / f"{k}.joblib")
                out[k] = measure(t, rows, alt)
        results[t] = out
    results["elapsed_seconds"] = time.perf_counter() - start
    dump(REPORT / "test.json", results)
