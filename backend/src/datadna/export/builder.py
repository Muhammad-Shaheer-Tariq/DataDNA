"""Explicit whitelist for export fields."""

from datetime import UTC, datetime

from datadna.export.schema import DataDNAExport


def build_export(profile, versions, clusters, graph):
    datasets = []
    for dataset in profile["datasets"]:
        columns = [
            {k: c[k] for k in ("name", "semantic_type", "type_confidence", "profile")}
            for c in dataset["columns"]
        ]
        datasets.append(dict(id=dataset["id"], rows=dataset["rows"], columns=columns))
    relations = []
    for _, _, j in graph.edges(data="join"):
        relations.append(
            dict(
                {k: j[k] for k in ("from", "to", "viability", "cardinality", "evidence", "status")},
                reviewed_by_human=j["status"] != "suggested",
            )
        )
    return DataDNAExport(
        datadna_version="0.1",
        generated_at=datetime.now(UTC),
        model_versions=versions,
        datasets=datasets,
        concept_clusters=clusters,
        relationships=relations,
        quality_flags=profile["quality_flags"],
    )
