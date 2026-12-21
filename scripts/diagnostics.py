"""Post-freeze diagnostics. This command never trains on test observations."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

import joblib
from datadna.evaluation.evaluate import ART, REPORT, dump, matrices, measure
from datadna.evaluation.models import TASKS, fit
from datadna.matching.assignment import assign
from datadna.profiling.embeddings import LocalMiniLM
from sklearn.metrics import f1_score


def assigned(rows, matcher):
    scores = matcher.probabilities([r["x"] for r in rows])[:, 1]
    groups = defaultdict(dict)
    for r, p in zip(rows, scores, strict=True):
        left, right = r["ref"].split(" -> ")
        key = r["group"], left.split(".")[0], right.split(".")[0]
        groups[key][left, right] = (r, p)
    truth = []
    predicted = []
    for pairs in groups.values():
        hits = assign(
            {k: p for k, (r, p) in pairs.items() if not r["partial"]}, matcher.threshold
        )
        for k, (r, _) in pairs.items():
            truth.append(
                "partial"
                if r["is_partial"]
                else "equivalent"
                if r["y"]
                else "non_match"
            )
            predicted.append(
                "partial"
                if r["partial"]
                else "equivalent"
                if k in hits
                else "non_match"
            )
    return dict(
        zip(
            ["equivalent", "partial", "non_match"],
            f1_score(
                truth,
                predicted,
                labels=["equivalent", "partial", "non_match"],
                average=None,
            ).tolist(),
            strict=True,
        )
    )


def main():
    models = {t: joblib.load(ART / f"{t}.joblib") for t in TASKS}
    encoder = (
        LocalMiniLM(Path.cwd())
        if json.loads((ART / "settings.json").read_text())["embeddings"]
        else None
    )
    start = perf_counter()
    final = matrices("test", models, encoder)
    elapsed = perf_counter() - start
    result = {
        "test_feature_seconds": elapsed,
        "columns_per_second": len(final["type_clf"]) / elapsed,
        "assigned_f1": assigned(final["matcher"], models["matcher"]),
    }
    # Withhold explicitly header-derived fields at inference. Physical dtype may still use headers.
    masked = [
        dict(
            r,
            x={
                k: v
                for k, v in r["x"].items()
                if not k.startswith("h_") and k != "rule"
            },
        )
        for r in final["type_clf"]
    ]
    result["masked_macro_f1"] = measure("type_clf", masked, models["type_clf"])[
        "macro_f1"
    ]
    cal = matrices("calibrate", models, encoder)
    valid = matrices("validate", models, encoder)
    for t in models:
        reference = (
            matrices(t, {}, None)[t]
            if t == "type_clf"
            else json.loads((ART / f"{t}_reference.json").read_text())
        )
        choice = json.loads((ART / f"{t}.json").read_text())["choice"]
        scores = []
        for seed in (42, 43, 44):
            clone = fit(reference, seed, choice == "forest")
            clone.calibrate(cal[t], t != "type_clf")
            metrics = measure(t, valid[t], clone)
            scores.append(metrics["macro_f1" if t == "type_clf" else "f1"])
        result[t] = {
            "validation_seeds": scores,
            "mean": mean(scores),
            "std": pstdev(scores),
        }
    dump(REPORT / "diagnostics.json", result)


if __name__ == "__main__":
    main()
