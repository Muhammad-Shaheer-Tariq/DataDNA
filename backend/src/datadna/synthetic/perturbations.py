"""Derive a second view without mutating the underlying entities."""

from random import Random

from datadna.semantic_types.taxonomy import SemanticType as T

Column = tuple[T, list[str]]
Table = dict[str, Column]


def make_view(
    base: Table, aliases: tuple[str, str, str], level: str, rng: Random
) -> tuple[Table, dict[str, int]]:
    """Project key, descriptor and city, then perturb a reproducible row sample."""
    (_, keys), (kind, values), (_, cities) = list(base.values())[:3]
    size = len(keys)
    hard = level == "hard"
    removed = 0 if level == "easy" else max(1, size // (3 if hard else 5))
    indices = rng.sample(range(size), size - removed)
    key, descriptor, place = aliases
    if removed:
        descriptor = descriptor[:2] + descriptor[-3:]
    projected = [values[i].upper() for i in indices]
    nulls = min(len(indices) - 1, max(1, len(indices) // (4 if hard else 10))) if removed else 0
    for i in rng.sample(range(len(indices)), nulls):
        projected[i] = ""

    if hard:
        descriptor = descriptor[:-2] + descriptor[-1] + descriptor[-2]
        place = "full_address"
    view: Table = {
        key: (T.ID, [keys[i].replace("-", "") if removed else keys[i] for i in indices]),
        descriptor: (kind, projected),
        place: (
            T.ADDRESS if hard else T.CITY,
            [f"{i + 1} Fiction Lane, {cities[i]}, US" if hard else cities[i] for i in indices],
        ),
    }
    if hard:
        view["audit_colour"] = (T.CATEGORY, [rng.choice(("red", "blue", "green")) for _ in indices])
        view["batch_token"] = (T.OTHER, [f"{rng.getrandbits(64):016x}" for _ in indices])
    return view, {
        "renamed_columns": 3,
        "abbreviations": int(bool(removed)),
        "uppercase_values": sum(
            values[i] != values[i].upper() and bool(v)
            for i, v in zip(indices, projected, strict=True)
        ),
        "removed_rows": removed,
        "key_reformats": len(indices) if removed else 0,
        "non_key_nulls": nulls,
        "header_typos": int(hard),
        "distractors": 2 if hard else 0,
        "address_expansions": len(indices) if hard else 0,
    }
