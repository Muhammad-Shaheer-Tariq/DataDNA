"""Local suggestion provenance and one effective vote per pseudonymous reviewer."""

import json
import sqlite3
from contextlib import closing
from uuid import uuid4

STATUS = {"accept": "accepted", "reject": "rejected", "unsure": "unsure"}


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS suggestions (
                id TEXT PRIMARY KEY, kind TEXT, features TEXT, version TEXT);
            CREATE TABLE IF NOT EXISTS votes (
                id TEXT PRIMARY KEY, suggestion TEXT, reviewer TEXT, decision TEXT,
                UNIQUE(suggestion,reviewer));
            """)

    def remember(self, items):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO suggestions VALUES (?,?,?,?)",
                [
                    (key, kind, json.dumps(features, allow_nan=False), version)
                    for key, kind, features, version in items
                ],
            )
            return {
                sid: STATUS[decision]
                for sid, decision in db.execute(
                    "SELECT suggestion,decision FROM votes ORDER BY rowid"
                )
            }

    def record(self, vote):
        with closing(sqlite3.connect(self.path)) as db, db:
            if not db.execute(
                "SELECT 1 FROM suggestions WHERE id=? AND kind=?",
                (vote.suggestion_id, vote.suggestion_type),
            ).fetchone():
                raise ValueError("Unknown suggestion or incorrect suggestion type")
            reviewer = vote.reviewer_id.strip()
            if not reviewer or len(reviewer) > 128:
                raise ValueError("Expected a pseudonymous reviewer ID")
            fid = uuid4().hex
            db.execute(
                "INSERT OR REPLACE INTO votes VALUES(?,?,?,?)",
                (fid, vote.suggestion_id, reviewer, vote.decision),
            )
            return {"feedback_id": fid, "status": "stored"}

    def summary(self):
        with closing(sqlite3.connect(self.path)) as db:
            totals = dict.fromkeys(STATUS, 0)
            totals.update(db.execute("SELECT decision,count(*) FROM votes GROUP BY decision"))
            return dict(totals, total=sum(totals.values()))
