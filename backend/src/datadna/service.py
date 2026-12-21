"""Single-process local inference service. Never persist uploaded records."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from itertools import combinations
from uuid import uuid4

from datadna.evaluation.evaluate import ART
from datadna.evaluation.models import TASKS, classify
from datadna.export.builder import build_export
from datadna.feedback.store import Store
from datadna.graph.builder import build
from datadna.joins.features import cardinality, evidence, risks
from datadna.key_policy import compare, scorer_input
from datadna.matching.assignment import assign
from datadna.matching.features import candidates, columns, partial
from datadna.monitoring.drift import drift
from datadna.profiling.embeddings import LocalMiniLM
from datadna.registry.mlflow_registry import configure_mlflow
from datadna.registry.release import resolve


def load_service(cfg):
    configure_mlflow(cfg)
    models = {}
    info = []
    for task in TASKS:
        model, version, run = resolve(task)
        models[task] = model
        info.append(
            dict(
                name=task,
                version=str(version.version),
                alias="production",
                trained_at=datetime.fromtimestamp(version.creation_timestamp / 1000, UTC),
                metrics=run.data.metrics,
            )
        )
        if task == "matcher":
            encoder = (
                LocalMiniLM(cfg.repo_root) if run.data.params["embeddings"] == "True" else None
            )
    return Service(cfg, models, info, encoder)


class Service:
    def __init__(self, cfg, models, info, encoder=None):
        self.cfg = cfg
        self.models = models
        self.info = info
        self.encoder = encoder
        self.versions = {r["name"]: r["version"] for r in info}
        self.store = Store(cfg.resolve_path(cfg.data.feedback) / "reviews.db")
        self.datasets = {}
        self.latest = []
        reference = ART / "matcher_reference.json"
        self.reference = (
            [r["x"] for r in json.loads(reference.read_text())] if reference.exists() else []
        )

    def drift(self):
        return drift(self.reference, self.latest)

    def prepare(self, name, data):
        cols = columns(data, self.cfg, self.encoder)
        classify(self.models["type_clf"], list(cols.values()))
        meta = dict(id="ds_" + uuid4().hex, name=name, rows=data.total_rows, columns=len(cols))
        return meta, cols, data.sampled_rows < data.total_rows

    def profile(self, ids):
        datasets = []
        flags = []
        for key in ids:
            meta, cols, sampled = self.datasets[key]
            out = []
            for name, c in cols.items():
                abstain = c.confidence < self.models["type_clf"].threshold or not c.values
                out.append(
                    dict(
                        name=name,
                        dtype=c.stats["dtype"],
                        semantic_type=c.label,
                        type_confidence=c.confidence,
                        abstained=abstain,
                        profile={k: c.stats[k] for k in ("null_ratio", "distinct_ratio")},
                    )
                )
                for issue, active in (
                    ("sampled", sampled),
                    ("missing_values", c.stats["null_ratio"] > 0),
                    ("low_confidence", abstain),
                ):
                    if active:
                        flags.append(dict(column=f"{key}.{name}", issue=issue))
            datasets.append(dict(meta, columns=out))
        return dict(datasets=datasets, quality_flags=flags)

    def analyze(self, ids, action):
        if action == "profile":
            return self.profile(ids)
        matches = []
        joins = []
        records = []
        latest = []
        for x, y in combinations(ids, 2):
            tables = {k: self.datasets[k][1] for k in (x, y)}
            refs = {f"{k}.{h}": c for k, cols in tables.items() for h, c in cols.items()}
            pairs = list(candidates(tables))
            comparisons=[compare(refs[a],refs[b]) for a,b in pairs]
            policy={ref:key for ref,(_,key) in zip(pairs,comparisons,strict=True)}
            features=[f for f,_ in comparisons]
            latest.extend(features)
            probs = self.models["matcher"].probabilities(features)[:, 1]
            chosen = assign(
                {
                    (a, b): p
                    for (a, b), p in zip(pairs, probs, strict=True)
                    if not policy[a, b].blocked
                    and not partial(refs[a], refs[b])
                    and refs[a].values
                    and refs[b].values
                },
                self.models["matcher"].threshold,
            )
            jf = [
                scorer_input(refs[a],refs[b],f,p,policy[a,b])
                for (a, b), f, p in zip(pairs, features, probs, strict=True)
            ]
            scores = self.models["join_scorer"].probabilities(jf)[:, 1]
            for (left, right), f, p, j, score in zip(
                pairs, features, probs, jf, scores, strict=True
            ):
                a, b = refs[left], refs[right]
                key=policy[left,right]
                if key.blocked or not a.values or not b.values:
                    continue

                def base(kind, features, left=left, right=right):
                    sid = sha256(
                        json.dumps([kind, left, right, self.versions], sort_keys=True).encode()
                    ).hexdigest()
                    version = self.versions["matcher" if kind == "match" else "join_scorer"]
                    records.append((sid, kind, features, version))
                    return {"from": left, "to": right, "suggestion_id": sid}

                if (left, right) in chosen or partial(a, b):
                    matches.append(
                        dict(
                            base("match", f),
                            probability=float(p),
                            match_kind="equivalent" if (left, right) in chosen else "partial",
                            evidence=dict(
                                name_sim=f["name"],
                                value_sim=f["value"],
                                embedding_sim=f["embedding"],
                                type_agreement=bool(f["agreement"]),
                            ),
                        )
                    )
                if j["overlap"] or j["compact"] or (left, right) in chosen:
                    card = cardinality(a, b)
                    flags = risks(a, b, j)
                    if key.padded:
                        flags.extend(["key_format_mismatch","normalization_required"])
                    if self.datasets[x][2] or self.datasets[y][2]:
                        flags.append("sampled")
                    joins.append(
                        dict(
                            base("join", j),
                            viability=float(score),
                            cardinality=card,
                            evidence=evidence(a, b),
                            risks=flags,
                            explanation=(
                                f"{card} on observed rows. "
                                + (
                                    "Viability assumes verified zero-padding normalization. "
                                    if key.padded
                                    else ""
                                )
                                + (", ".join(flags) or "Verify key coverage before joining.")
                            ),
                        )
                    )
        statuses = self.store.remember(records)
        for row in matches + joins:
            row["status"] = statuses.get(row["suggestion_id"], "suggested")
        self.latest = latest
        matches.sort(key=lambda m: -m["probability"])
        joins.sort(key=lambda j: -j["viability"])
        clusters, graph = build(matches, joins)
        if action == "match":
            return dict(matches=matches, concept_clusters=clusters)
        if action == "joins":
            return dict(joins=joins)
        return build_export(self.profile(ids), self.versions, clusters, graph)
