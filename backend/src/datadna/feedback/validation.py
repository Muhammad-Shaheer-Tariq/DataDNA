"""Only validated, unanimous and version-compatible binary votes can train a scorer."""

import json
import math
import sqlite3
from contextlib import closing


def validated(path, kind, version, keys, *, simulation=False):
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute(
            """SELECT s.id,s.features,min(v.decision),max(v.decision)
        FROM suggestions s JOIN votes v ON v.suggestion=s.id
        WHERE s.kind=? AND s.version=? AND v.decision IN ('accept','reject')
        AND (v.reviewer LIKE 'simulated-%')=? GROUP BY s.id ORDER BY s.id""",
            (kind, version, int(simulation)),
        )
        for sid, features, a, b in rows:
            x = json.loads(features)
            if (
                a == b
                and set(x) == set(keys)
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in x.values())
            ):
                yield {"ref": sid, "x": x, "y": int(a == "accept"), "group": "reviews"}
