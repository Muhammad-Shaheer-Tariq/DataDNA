"""Evaluate a challenger on fixed development and separate simulated feedback families."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joblib
from mlflow import MlflowClient

from datadna.evaluation.evaluate import ART, REPORT, dump, matrices
from datadna.evaluation.metrics import binary
from datadna.evaluation.models import TASKS, classify, fit
from datadna.feedback.store import Store
from datadna.feedback.validation import validated
from datadna.ingestion.sampler import Dataset
from datadna.joins.features import join_features
from datadna.matching.features import columns, pair
from datadna.profiling.embeddings import LocalMiniLM
from datadna.registry.mlflow_registry import configure_mlflow
from datadna.registry.release import register, resolve
from datadna.retraining.gate import decide, rollback
from datadna.retraining.trigger import ready


def feedback_family(domain, cfg, models, encoder):
    """Two independent feedback-only fixtures. No overlap with model selection or test."""
    if domain == "museum":
        headers = ("exhibit_id", "gallery", "room", "insured", "title")
        aliases = ("item_code", "wing", "location", "covered", "display")
    else:
        headers = ("plan_id", "billing_cycle", "region", "active", "plan_name")
        aliases = ("subscription_no", "frequency", "area", "enabled", "offering")

    def table(names, indices):
        rows = tuple(
            (
                f"{domain}-{i:04}",
                f"group{i % 4}",
                f"zone{i % 3}",
                str(i % 2 == 0),
                f"{domain} description {i % 7}",
            )
            for i in indices
        )
        return list(columns(Dataset(names, len(rows), rows), cfg, encoder).values())

    a = table(headers, range(60))
    b = table(aliases, [i % 60 for i in range(180)])
    classify(models["type_clf"], a + b)
    result = {"matcher": [], "join_scorer": []}
    for i, j in product(range(len(a)), range(len(b))):
        x = pair(a[i], b[j])
        p = models["matcher"].probabilities([x])[0, 1]
        for t, features, y in [
            ("matcher", x, i == j),
            ("join_scorer", join_features(a[i], b[j], x, float(p)), i == j == 0),
        ]:
            result[t].append(dict(group=domain, ref=f"{domain}-{t}-{i}-{j}", x=features, y=int(y)))
    return result


def simulate(rows, kind, version, noise, seed, path):
    store = Store(path)
    store.remember([(r["ref"], kind, r["x"], version) for r in rows])
    flipped = set(Random(seed).sample(range(len(rows)), round(len(rows) * noise)))
    for i, r in enumerate(rows):
        yes = bool(r["y"]) ^ (i in flipped)
        store.record(
            SimpleNamespace(
                suggestion_id=r["ref"],
                suggestion_type=kind,
                decision="accept" if yes else "reject",
                reviewer_id="simulated-batch",
            )
        )
    return list(validated(path, kind, version, rows[0]["x"], simulation=True))


def score(task, rows, model):
    return binary(rows, model.probabilities([r["x"] for r in rows])[:, 1], model.threshold)


def compare(task, old, new, benchmark, holdout):
    groups = {"benchmark": benchmark, "holdout": holdout}
    for d in ("easy", "medium", "hard"):
        groups[d] = [r for r in benchmark if r["group"].endswith("/" + d)]
    for family in sorted({r["group"].split("/")[0] for r in benchmark}):
        groups[family] = [r for r in benchmark if r["group"].startswith(family + "/")]
    return {k: [score(task, rows, m)["f1"] for m in (old, new)] for k, rows in groups.items()}


def run(real=False, drifted=False):
    cfg = configure_mlflow()
    loaded = {t: resolve(t) for t in TASKS}
    models = {t: v[0] for t, v in loaded.items()}
    encoder = (
        LocalMiniLM(cfg.repo_root)
        if loaded["matcher"][2].data.params["embeddings"] == "True"
        else None
    )
    freeze = REPORT / "gate_reference.json"
    if not freeze.exists():
        dump(freeze, matrices("validate", models, encoder))
    benchmark = json.loads(freeze.read_text())
    reviews = feedback_family("museum", cfg, models, encoder)
    holdout = feedback_family("subscriptions", cfg, models, encoder)
    client = MlflowClient()
    mode = "reviewed" if real else "simulation"
    for task, kind in [("matcher", "match"), ("join_scorer", "join")]:
        prior = json.loads((ART / f"{task}_reference.json").read_text())
        incumbent = str(loaded[task][1].version)
        with TemporaryDirectory() as temp:
            if real:
                path = cfg.resolve_path(cfg.data.feedback) / "reviews.db"
                if not path.exists():
                    continue
                rows = list(validated(path, kind, incumbent, prior[0]["x"]))
                if not ready(rows, drifted):
                    print(task, "insufficient validated feedback")
                    continue
                batches = [("reviewed", rows)]
            else:
                batches = [
                    (
                        str(rate),
                        simulate(
                            reviews[task],
                            kind,
                            incumbent,
                            rate,
                            cfg.seed,
                            Path(temp) / f"{rate}.db",
                        ),
                    )
                    for rate in (0, 0.1, 0.2)
                ]
            audit = {}
            for key, rows in batches:
                if not ready(rows, drifted):
                    raise ValueError("Insufficient validated feedback")
                challenger = fit(prior + rows, cfg.seed)
                challenger.temperature = models[task].temperature
                challenger.threshold = models[task].threshold
                scores = compare(task, models[task], challenger, benchmark[task], holdout[task])
                audit[key] = {
                    "votes": len(rows),
                    "accept": sum(r["y"] for r in rows),
                    "f1": scores,
                    "holdout_p3": [
                        score(task, holdout[task], m)["precision_at_3"]
                        for m in (models[task], challenger)
                    ],
                }
                if key in ("0", "reviewed"):
                    candidate = challenger
                    candidate_scores = scores
            path = Path(temp) / f"{task}.joblib"
            joblib.dump(candidate, path)
            record = register(
                task,
                path,
                {
                    "benchmark_f1": candidate_scores["benchmark"][1],
                    "holdout_f1": candidate_scores["holdout"][1],
                },
            )
            decision = decide(
                client,
                "datadna_" + task,
                incumbent,
                record["version"],
                candidate_scores,
                allow_promotion=real,
            )
            result = dict(
                mode=mode,
                task=task,
                champion=incumbent,
                challenger=record["version"],
                run=record["run"],
                audit=audit,
                decision=decision,
            )
            dump(REPORT / f"{mode}_{task}.json", result)
            client.log_dict(record["run"], result, "gate.json")
            print(task, decision["promoted"], decision["reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["simulate", "reviewed", "rollback"])
    parser.add_argument("--task", choices=["matcher", "join_scorer"])
    parser.add_argument("--drifted", action="store_true", help="Operator confirmed a drift alert")
    args = parser.parse_args()
    if args.action == "rollback":
        if not args.task:
            parser.error("Specify --task")
        configure_mlflow()
        rollback("datadna_" + args.task)
    else:
        run(args.action == "reviewed", args.drifted)
