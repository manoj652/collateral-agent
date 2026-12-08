"""Margin calls and notices (SQLite) with maker-checker.

The agent drafts a notice; code checks every number and appends the standing settlement instructions; only a
named checker's approval writes it to the outbox, after re-computing the call (a stale notice is refused).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .audit import AuditLog
from .engine import Market, NettingSet, margin_call
from .sample import SSI

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (id TEXT NOT NULL, run_id TEXT NOT NULL, netting_set TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (run_id, id));
CREATE TABLE IF NOT EXISTS notices (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, call_id TEXT NOT NULL, netting_set TEXT NOT NULL, counterparty TEXT NOT NULL,
  direction TEXT NOT NULL, amount INTEGER NOT NULL, currency TEXT NOT NULL, value_date TEXT NOT NULL, body TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', maker TEXT NOT NULL, checker TEXT, decided_at TEXT, content_hash TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS one_notice_per_call ON notices(run_id, call_id);
"""
_MACHINE = re.compile(r"(^|[^a-z])(agent|bot|system|service|svc|auto|automation|robot|ai)([^a-z]|$)", re.I)


class NoticeError(ValueError):
    pass


def chash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, default=str, separators=(",", ":")).encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def save_call(self, run_id: str, call: dict) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO calls VALUES (?,?,?,?)",
                (call["id"], run_id, call["netting_set"], json.dumps(call)),
            )

    def call(self, run_id: str, call_id: str) -> dict | None:
        r = self.db.execute("SELECT body FROM calls WHERE run_id=? AND id=?", (run_id, call_id)).fetchone()
        return None if r is None else json.loads(r["body"])

    def create_notice(self, run_id: str, call: dict, body: str, maker: str) -> str:
        n = self.db.execute("SELECT COUNT(*) FROM notices").fetchone()[0] + 1
        nid = f"NTC-{n:05d}"
        amount = abs(call["amount"])
        h = chash(call["id"], call["direction"], amount, call["currency"], call["value_date"], body)
        with self.db:
            self.db.execute(
                "INSERT INTO notices (id, run_id, call_id, netting_set, counterparty, direction, amount, currency, "
                "value_date, body, maker, content_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (nid, run_id, call["id"], call["netting_set"], call["counterparty"], call["direction"], amount,
                 call["currency"], call["value_date"], body, maker, h),
            )  # fmt: skip
        return nid

    def notice(self, nid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM notices WHERE id=?", (nid,)).fetchone()
        return None if r is None else dict(r)

    def notices(self, run_id: str | None = None, status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM notices WHERE 1=1", []
        if run_id:
            sql += " AND run_id=?"
            args.append(run_id)
        if status:
            sql += " AND status=?"
            args.append(status)
        return [dict(r) for r in self.db.execute(sql + " ORDER BY id", args)]


def render(n: dict) -> str:
    verb = "Margin call" if n["direction"] == "call" else "Return of collateral"
    return (
        f"{verb} {n['call_id']} ({n['id']})\nCounterparty: {n['counterparty']}\nValue date: {n['value_date']}\n\n"
        f"{n['body']}\n\nSettlement instructions on file: {SSI[n['counterparty']]}\n"
        "(Instructions are never changed by e-mail or chat. Changes go through the standing-data process.)\n"
    )


def approve(store: Store, nid: str, checker: str, audit: AuditLog, sets: dict[str, NettingSet], market: Market,
            today, outbox: Path) -> Path:  # fmt: skip
    n = store.notice(nid)
    if n is None:
        raise NoticeError(f"unknown notice {nid}")
    if n["status"] != "pending":
        raise NoticeError(f"{nid} is {n['status']}")
    who = (checker or "").strip()
    if not who or who.lower() == n["maker"].lower() or _MACHINE.search(who):
        raise NoticeError("the checker must be a named person other than the maker (four-eyes)")
    allowed = {x.strip().lower() for x in os.environ.get("COLLAT_CHECKERS", "").split(",") if x.strip()}
    if allowed and who.lower() not in allowed:
        raise NoticeError(f"{who} is not an authorised checker")
    if chash(n["call_id"], n["direction"], n["amount"], n["currency"], n["value_date"], n["body"]) != n["content_hash"]:
        raise NoticeError(f"{nid} was modified after it was drafted")
    fresh = margin_call(sets[n["netting_set"]], market, today)
    if fresh.direction != n["direction"] or abs(fresh.amount) != n["amount"]:
        raise NoticeError(
            f"{nid} is stale: the call is now {fresh.direction} {abs(fresh.amount):,}; re-run the margin process"
        )
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{nid}.txt"
    path.write_text(render(n), encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with store.db:
        store.db.execute("UPDATE notices SET status='sent', checker=?, decided_at=? WHERE id=?", (who, now, nid))
    audit.write("approval", n["run_id"], notice=nid, checker=who, decision="sent", content_hash=n["content_hash"])
    return path
