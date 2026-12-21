"""Directional statistics computed on retained observations."""


def evidence(a, b):
    shared = len(a.values & b.values)
    return {
        "containment_from_to": shared / max(1, len(a.values)),
        "containment_to_from": shared / max(1, len(b.values)),
        "uniqueness_from": a.stats["distinct_ratio"],
        "uniqueness_to": b.stats["distinct_ratio"],
    }


def cardinality(a, b):
    x, y = [c.stats["distinct_ratio"] == 1 for c in (a, b)]
    return ("1" if x else "N") + ":" + ("1" if y else ("N" if x else "M"))


def join_features(a, b, p, prob):
    return {
        **evidence(a, b),
        "match": prob,
        "compact": p["compact"],
        "overlap": p["value"],
        "nulls": max(a.stats["null_ratio"], b.stats["null_ratio"]),
        "both_id": int(a.label == b.label == "id"),
    }


def risks(a, b, f):
    flags = []
    if cardinality(a, b) == "N:M":
        flags.append("row_explosion")
    if f["overlap"] and max(f["uniqueness_from"], f["uniqueness_to"]) < 0.2:
        flags.append("low_cardinality_overlap")
    if f["compact"] > f["overlap"] + 0.15:
        flags.append("key_format_mismatch")
    if {a.label, b.label} & {"person_name", "address", "email", "postal_code", "phone", "city"}:
        flags.append("re_identification")
    if f["nulls"]:
        flags.append("missing_values")
    return flags
