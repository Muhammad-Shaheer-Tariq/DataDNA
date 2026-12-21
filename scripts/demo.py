"""Exercise a running local API using public contract samples and simulated feedback."""

from pathlib import Path

import httpx


def demo(client):
    def get(route):
        return client.get(route).raise_for_status().json()

    assert get("/health")["models_loaded"]
    print("versions", [(m["name"], m["version"]) for m in get("/model-info")["models"]])
    files = [
        ("files", (p.name, p.read_bytes()))
        for p in sorted(Path("contracts/sample_data").glob("*.csv"))
    ]
    uploaded = (
        client.post("/datasets", files=files).raise_for_status().json()["datasets"]
    )
    payload = {"dataset_ids": [d["id"] for d in uploaded]}
    assert len(get("/datasets")["datasets"]) >= len(uploaded)

    def post(path):
        return client.post(path, json=payload).raise_for_status().json()

    profile = post("/profile")
    matches = post("/match")["matches"]
    joins = post("/joins")["joins"]
    assert matches and joins
    before = get("/feedback/summary")["total"]
    for kind, item in (("match", matches[0]), ("join", joins[0])):
        client.post(
            "/feedback",
            json={
                "suggestion_id": item["suggestion_id"],
                "suggestion_type": kind,
                "decision": "accept",
                "reviewer_id": "simulated-demo",
            },
        ).raise_for_status()
    assert get("/feedback/summary")["total"] == before + 2
    assert post("/match")["matches"][0]["status"] == "accepted"
    doc = post("/dna")
    assert any(
        j["reviewed_by_human"] and j["status"] == "accepted"
        for j in doc["relationships"]
    )
    print(
        "datasets",
        len(profile["datasets"]),
        "matches",
        len(matches),
        "joins",
        len(joins),
        "clusters",
        len(doc["concept_clusters"]),
        "votes added",
        2,
        "drift",
        get("/monitoring/drift")["status"],
    )


if __name__ == "__main__":
    with httpx.Client(
        base_url="http://127.0.0.1:8000", timeout=120, trust_env=False
    ) as client:
        demo(client)
