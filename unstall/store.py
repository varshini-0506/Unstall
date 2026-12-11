"""SQLite persistence: closed sessions, optional per-request log, learner state.

One connection in WAL mode behind a lock; callers run it in a worker thread (asyncio.to_thread),
so the event loop never blocks on disk.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  sid TEXT PRIMARY KEY, segment TEXT, policy TEXT, holdout INTEGER, forced INTEGER, shadow_policy TEXT,
  created REAL, closed REAL, n_requests INTEGER, forked_at INTEGER, n_restarts INTEGER, stopped INTEGER,
  prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER, latency_s REAL, cost REAL,
  tokens_removed INTEGER, outcome TEXT, confidence REAL, outcome_source TEXT, reason TEXT, loop_len INTEGER,
  label_rule TEXT, explicit INTEGER
);
CREATE INDEX IF NOT EXISTS sessions_closed ON sessions(closed);
CREATE TABLE IF NOT EXISTS requests (
  t REAL, sid TEXT, segment TEXT, n INTEGER, format TEXT, policy TEXT, action TEXT, note TEXT,
  msgs_in INTEGER, msgs_out INTEGER, fails INTEGER, total_fails INTEGER, last_verdict TEXT, loop_len INTEGER,
  prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER, latency_s REAL, cost REAL, status INTEGER
);
CREATE INDEX IF NOT EXISTS requests_sid ON requests(sid, n);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, t REAL);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        if path != ":memory:" and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a database was created."""
        want = {"sessions": {"label_rule": "TEXT", "explicit": "INTEGER"},
                "requests": {"segment": "TEXT", "format": "TEXT", "fails": "INTEGER", "total_fails": "INTEGER",
                             "last_verdict": "TEXT", "loop_len": "INTEGER", "cost": "REAL"}}
        for table, cols in want.items():
            have = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for c, typ in cols.items():
                if c not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {c} {typ}")

    def save_session(self, row: dict) -> None:
        cols = ",".join(row)
        qs = ",".join("?" for _ in row)
        with self._lock:
            self.db.execute(f"INSERT OR REPLACE INTO sessions ({cols}) VALUES ({qs})", list(row.values()))

    def log_request(self, row: dict) -> None:
        cols = ",".join(row)
        qs = ",".join("?" for _ in row)
        with self._lock:
            self.db.execute(f"INSERT INTO requests ({cols}) VALUES ({qs})", list(row.values()))

    def put(self, k: str, v) -> None:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO kv (k, v, t) VALUES (?, ?, ?)", (k, json.dumps(v), time.time()))

    def get(self, k: str):
        with self._lock:
            r = self.db.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def sessions(self, since: float = 0.0, limit: int = 100000) -> list[dict]:
        with self._lock:
            cur = self.db.execute("SELECT * FROM sessions WHERE closed >= ? ORDER BY closed LIMIT ?", (since, limit))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def requests_of(self, sids: list[str]) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        with self._lock:
            for i in range(0, len(sids), 500):
                chunk = sids[i:i + 500]
                q = ",".join("?" for _ in chunk)
                cur = self.db.execute(f"SELECT * FROM requests WHERE sid IN ({q}) ORDER BY sid, n", chunk)
                names = [d[0] for d in cur.description]
                for r in cur.fetchall():
                    d = dict(zip(names, r))
                    out.setdefault(d["sid"], []).append(d)
        return out

    def close(self) -> None:
        with self._lock:
            self.db.close()
