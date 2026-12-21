"""Closed synthetic schemas for grouped experiments, separate from the smoke set."""

from itertools import combinations
from pathlib import Path

from datadna.config import load_config
from datadna.semantic_types.taxonomy import SemanticType as T
from datadna.synthetic.generator import FAMILIES, Family, generate

# Entity key, descriptor, locality, overlap trap, view aliases, event reference.
SCHEMAS = {
    "library": (
        "branches holdings loans",
        "branch_id branch_title city region",
        "LocationID LibraryName Town",
        "checkout_branch",
    ),
    "hotel": (
        "hotels properties bookings",
        "hotel_code property_name resort_city tier",
        "VenueID InnTitle Municipality",
        "venue_ref",
    ),
    "sports": (
        "clubs squads fixtures",
        "club_no club_name home_city league",
        "TeamID TeamTitle Town",
        "home_team",
    ),
    "clinic": (
        "suppliers vendors deliveries",
        "vendor_id company_name depot_city sector",
        "FirmNo VendorName Origin",
        "source_id",
    ),
    "music": (
        "venues halls concerts",
        "hall_code hall_name town circuit",
        "PlaceID VenueName City",
        "stage_ref",
    ),
    "lab": (
        "stations sensors observations",
        "station_no site_name city zone",
        "GaugeID StationTitle Place",
        "sensor_ref",
    ),
    "transit": (
        "stops platforms departures",
        "stop_id stop_name city district",
        "PlatformNo StationName Town",
        "boarding_id",
    ),
    "utility": (
        "meters assets readings",
        "meter_no meter_label service_city tariff",
        "DeviceID AssetName City",
        "device_ref",
    ),
    "rail": (
        "terminals depots arrivals",
        "terminal_id terminal_name city corridor",
        "DepotRef HubTitle Town",
        "destination_id",
    ),
}
ROLES = {
    "type_clf": ("retail", "library", "hotel"),
    "matcher": ("sports", "clinic"),
    "join_scorer": ("music", "lab"),
    "calibrate": ("transit",),
    "validate": ("education", "utility"),
    "test": ("inventory", "rail"),
}
ROOT = Path("data/synthetic/grouped")


def enrich(name, base, child, rng, fake, dates):
    """Domain-specific observations with fictional identifiers and fixed-date offsets."""
    n = len(next(iter(base.values()))[1])
    m = len(dates)

    def field(table, key, kind, fn):
        table[key] = (kind, [fn(i) for i in range(n if table is base else m)])

    descriptor = list(base)[1]
    field(base, descriptor, T.FREE_TEXT, lambda i: f"{fake.color_name()} {name} {i}")
    if name == "library":
        field(base, "catalog_url", T.URL, lambda i: f"https://example.org/books/{i}")
        field(child, "book_isbn", T.ID, lambda i: f"BK{rng.randrange(500):05}")
        child["due_date"] = (T.DATE, dates)
        field(child, "renewals", T.QUANTITY, lambda i: str(rng.randrange(5)))
    elif name == "hotel":
        field(base, "open", T.BOOLEAN, lambda i: str(bool(i % 2)))
        field(child, "check_in", T.DATE, lambda i: dates[i])
        field(child, "discount", T.PERCENTAGE, lambda i: f"{rng.randrange(50)}%")
        field(child, "room_rate", T.AMOUNT, lambda i: f"{rng.randrange(400)}.50")
    elif name == "sports":
        field(child, "away_team", T.FREE_TEXT, lambda i: fake.color_name() + " visitors")
        field(child, "goals", T.QUANTITY, lambda i: str(rng.randrange(8)))
        child["match_day"] = (T.DATE, dates)
    elif name == "clinic":
        field(child, "lot", T.ID, lambda i: f"RX-{i:06}")
        field(child, "doses", T.QUANTITY, lambda i: str(rng.randrange(500)))
        child["expiry"] = (T.DATE, dates)
    elif name == "music":
        field(base, "capacity", T.QUANTITY, lambda i: str(100 + i))
        field(child, "performance", T.FREE_TEXT, lambda i: fake.sentence())
        field(child, "doors_at", T.DATETIME, lambda i: dates[i] + "T19:00:00Z")
    elif name == "lab":
        field(child, "temperature_c", T.OTHER, lambda i: f"{rng.uniform(-5, 40):.2f}")
        field(child, "humidity", T.PERCENTAGE, lambda i: f"{rng.randrange(101)}%")
    elif name == "transit":
        field(child, "route", T.CATEGORY, lambda i: f"line {i % 10}")
        field(child, "departure", T.DATETIME, lambda i: dates[i] + "T08:15:00Z")
        field(base, "accessible", T.BOOLEAN, lambda i: str(bool(i % 2)))
    elif name == "utility":
        field(child, "kwh", T.OTHER, lambda i: f"{rng.random() * 100:.3f}")
        field(child, "charge", T.AMOUNT, lambda i: f"{rng.randrange(90)}.99")
        child["reading_date"] = (T.DATE, dates)
    elif name == "rail":
        field(child, "service_no", T.ID, lambda i: f"TR-{i:05}")
        field(child, "passengers", T.QUANTITY, lambda i: str(rng.randrange(400)))
        field(child, "cancelled", T.BOOLEAN, lambda i: str(i % 10 == 0))
        field(child, "arrival_time", T.DATETIME, lambda i: dates[i] + "T10:00:00Z")


def expand(labels, tables):
    """Define negatives only within these planted closed schemas."""
    parent, view, event = [[f"{t}.{k}" for k in table] for t, table in tables.items()]
    matches = labels["matches"]
    joins = labels["joins"]
    matches.append({"from": view[0], "to": event[0], "kind": "equivalent"})
    joins.append(dict(joins[0], **{"from": view[0], "to": event[0], "cardinality": "1:N"}))
    for a, b in combinations((parent, view, event), 2):
        for left in a:
            for right in b:
                pair = {"from": left, "to": right}
                if not any(r["from"] == left and r["to"] == right for r in matches):
                    matches.append(dict(pair, kind="non_match"))
    for a, b in [(parent[0], event[2]), (parent[1], event[0]), (parent[2], view[2])]:
        joins.append(
            {
                "from": a,
                "to": b,
                "positive": False,
                "safe_as_is": False,
                "normalization_required": False,
                "risks": ["unrelated_or_nonkey"],
            }
        )


def main():
    families = list(FAMILIES)
    for name, (tables, headers, aliases, fk) in SCHEMAS.items():
        split = (
            "test"
            if name in ROLES["test"]
            else "validation"
            if name in ROLES["validate"] + ROLES["calibrate"]
            else "train"
        )
        families.append(
            Family(
                name,
                split,
                tuple(tables.split()),
                tuple(headers.split()),
                tuple(aliases.split()),
                fk,
            )
        )
    generate(load_config(), ROOT, families=families, enrich=enrich, expand=expand)


if __name__ == "__main__":
    main()
