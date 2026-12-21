"""A drift signal may expedite review but cannot create labels."""


def ready(rows, drifted=False):
    minimum = 10 if drifted else 20
    return len(rows) >= minimum and {r["y"] for r in rows} == {0, 1}
