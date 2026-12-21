"""Generate independent fictional families and sparse labelled relationships."""

import csv
import json
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from random import Random

from faker import Faker

from datadna.config import AppConfig
from datadna.semantic_types.taxonomy import SemanticType as T
from datadna.synthetic.perturbations import Table, make_view

REFERENCE = date(2025, 1, 1)


@dataclass(frozen=True)
class Family:
    name: str
    split: str
    tables: tuple[str, str, str]
    headers: tuple[str, str, str, str]
    aliases: tuple[str, str, str]
    foreign_key: str


FAMILIES = (
    Family(
        "retail",
        "train",
        ("customers", "customer_views", "orders"),
        ("customer_id", "customer_name", "city", "segment"),
        ("ClientNo", "FullName", "Town"),
        "buyer_id",
    ),
    Family(
        "education",
        "validation",
        ("students", "student_views", "enrolments"),
        ("student_no", "student_name", "home_city", "faculty"),
        ("LearnerID", "PupilName", "Locality"),
        "learner_no",
    ),
    Family(
        "inventory",
        "test",
        ("products", "product_views", "stock_movements"),
        ("product_code", "product_title", "origin_city", "department"),
        ("SKU", "ItemLabel", "SourceTown"),
        "item_code",
    ),
)


def build_tables(
    f: Family, n: int, m: int, rng: Random, fake: Faker, enrich=None
) -> tuple[Table, Table]:
    """Construct clean parent and event columns before view transformations."""
    key, descriptor, city, group = f.headers
    keys = [f"{f.name[0].upper()}-{i:06d}" for i in range(n)]
    parents = [i % min(n, m - 1) for i in range(m)]
    rng.shuffle(parents)
    groups = [f"{group}_{i % min(4, n // 2, m // 2)}" for i in range(n)]
    products = f.name == "inventory"
    base: Table = {
        key: (T.ID, keys),
        descriptor: (
            T.FREE_TEXT if products else T.PERSON_NAME,
            [
                f"{fake.color_name()} sample {rng.choice(('lamp', 'desk', 'chair'))}"
                if products
                else f"{fake.first_name()} Example"
                for _ in keys
            ],
        ),
        city: (T.CITY, [rng.choice(("Demo Bay", "Testville", "Sample Falls")) for _ in keys]),
        group: (T.CATEGORY, groups),
    }
    child: Table = {
        f.foreign_key: (T.ID, [keys[i] for i in parents]),
        group: (T.CATEGORY, [groups[i] for i in parents]),
        f"{f.tables[2]}_id": (T.ID, [f"EV-{i:07d}" for i in range(m)]),
    }
    dates = [(REFERENCE - timedelta(days=rng.randrange(730))).isoformat() for _ in parents]
    if enrich and f not in FAMILIES:
        enrich(f.name, base, child, rng, fake, dates)
    elif f.name == "retail":
        base.update(
            {
                "email": (T.EMAIL, [f"buyer{i}@example.com" for i in range(n)]),
                "phone": (T.PHONE, [f"+1-202-555-01{i % 100:02d}" for i in range(n)]),
                "postal_code": (T.POSTAL_CODE, [fake.postcode() for _ in keys]),
                "country": (T.COUNTRY, ["United States"] * n),
            }
        )
        child["total"] = (T.AMOUNT, [f"{rng.randrange(100, 50000) / 100:.2f}" for _ in parents])
        child["ordered_at"] = (T.DATETIME, [d + "T12:00:00Z" for d in dates])
    elif f.name == "education":
        base["active"] = (T.BOOLEAN, [rng.choice(("true", "false")) for _ in keys])
        child["enrolled_on"] = (T.DATE, dates)
        child["attendance"] = (T.PERCENTAGE, [f"{rng.randrange(101)}%" for _ in parents])
    else:
        base["listing"] = (T.URL, [f"https://example.org/items/{k}" for k in keys])
        child["units"] = (T.QUANTITY, [str(rng.randint(1, 50)) for _ in parents])
        child["movement_note"] = (T.FREE_TEXT, [fake.sentence() for _ in parents])
    return base, child


def ground_truth(tables: dict[str, Table], level: str) -> dict:
    """Build sparse labels from actual emitted headers and reject dangling references."""
    columns = {
        f"{name}.{header}": kind
        for name, table in tables.items()
        for header, (kind, _) in table.items()
    }
    parent, view, child = [[f"{name}.{h}" for h in table] for name, table in tables.items()]
    matches, joins = [], []

    def match(a: str, b: str, kind: str) -> None:
        matches.append({"from": a, "to": b, "kind": kind})

    def join(a: str, b: str, cardinality: str, positive: bool, normalize: bool = False) -> None:
        risks = ["key_format_mismatch"] if normalize else []
        if not positive:
            risks = ["low_cardinality_overlap", "row_explosion"]
        joins.append(
            {
                "from": a,
                "to": b,
                "cardinality": cardinality,
                "positive": positive,
                "risks": risks,
                "normalization_required": normalize,
                "safe_as_is": positive and not normalize,
            }
        )

    match(parent[0], view[0], "equivalent")
    match(parent[1], view[1], "equivalent")
    match(parent[2], view[2], "partial" if level == "hard" else "equivalent")
    match(parent[0], child[0], "equivalent")
    match(parent[3], child[1], "equivalent")
    match(parent[0], child[2], "non_match")
    join(parent[0], view[0], "1:1", True, level != "easy")
    join(parent[0], child[0], "1:N", True)
    join(child[0], parent[0], "N:1", True)
    join(parent[3], child[1], "N:M", False)
    for pair in matches + joins:
        if pair["from"] not in columns or pair["to"] not in columns:
            raise ValueError("Unknown labelled column")
    return {"version": "1.0", "semantic_types": columns, "matches": matches, "joins": joins}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def generate(
    config: AppConfig,
    output_dir: Path | None = None,
    *,
    families=FAMILIES,
    enrich=None,
    expand=None,
) -> Path:
    """Write configured scenarios and return the repository-relative path index location."""
    root = config.repo_root
    out = root / (output_dir or config.data.synthetic)
    sizes = config.synthetic
    scenarios = []

    def relative(path: Path) -> str:
        return Path(os.path.relpath(path, root)).as_posix()

    for f in families:
        seed = f"{config.seed}:{f.name}"
        fake = Faker("en_US")
        fake.seed_instance(seed)
        base, child = build_tables(f, sizes.entities, sizes.children, Random(seed), fake, enrich)
        for level in ("easy", "medium", "hard"):
            folder = out / f.name / level
            folder.mkdir(parents=True, exist_ok=True)
            view, counts = make_view(base, f.aliases, level, Random(f"{seed}:{level}"))
            tables = dict(zip(f.tables, (base, view, child), strict=True))
            labels = ground_truth(tables, level)
            if expand:
                expand(labels, tables)
            paths = {}
            for name, table in tables.items():
                path = folder / f"{name}.csv"
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerow(table)
                    writer.writerows(zip(*(values for _, values in table.values()), strict=True))
                paths[name] = relative(path)
            label_path = folder / "labels.json"
            write_json(label_path, labels)
            scenarios.append(
                {
                    "family": f.name,
                    "split": f.split,
                    "difficulty": level,
                    "tables": paths,
                    "labels": relative(label_path),
                    "transformations": counts,
                }
            )
    manifest = out / "manifest.json"
    write_json(
        manifest,
        {
            "version": "1.0",
            "seed": config.seed,
            "reference_date": REFERENCE.isoformat(),
            "sizes": sizes.model_dump(),
            "scenarios": scenarios,
        },
    )
    return manifest
