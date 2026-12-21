"""Keep partial suggestions out of equivalence components."""

import networkx as nx


def build(matches, joins):
    concepts = nx.Graph()
    graph = nx.MultiGraph()
    for m in matches:
        if m["match_kind"] == "equivalent" and m["status"] != "rejected":
            concepts.add_edge(m["from"], m["to"], weight=m["probability"])
    clusters = []
    for i, nodes in enumerate(nx.connected_components(concepts), 1):
        clusters.append(
            {
                "concept": f"concept_{i}",
                "members": sorted(nodes),
                "confidence": min(
                    nx.get_edge_attributes(concepts.subgraph(nodes), "weight").values()
                ),
            }
        )
    for j in joins:
        graph.add_edge(
            j["from"].split(".", 1)[0], j["to"].split(".", 1)[0], weight=j["viability"], join=j
        )
    return clusters, graph
