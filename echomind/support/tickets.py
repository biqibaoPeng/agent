"""SQLite work queue. Each transition and its audit event commit together."""

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class Conflict(Exception):
    """Stale version or unsupported state transition."""


@dataclass(frozen=True)
class TicketRegistration:
    ticket_id: str
    status: str
    created: bool


class TicketStore:
    transitions = {"open": "in_progress", "in_progress": "resolved"}

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS ticket (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conv_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('open','in_progress','resolved')),
                    version INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_conversation
                  ON ticket(user_id, conv_id) WHERE status != 'resolved';
                CREATE INDEX IF NOT EXISTS queue ON ticket(status, created_at);
                CREATE TABLE IF NOT EXISTS ticket_event (
                    ticket_id TEXT REFERENCES ticket(id),
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    at TEXT NOT NULL,
                    actor TEXT NOT NULL DEFAULT 'system',
                    PRIMARY KEY (ticket_id, version)
                );
                """
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(ticket_event)")}
            if "actor" not in columns:
                db.execute(
                    "ALTER TABLE ticket_event ADD COLUMN actor TEXT NOT NULL DEFAULT 'system'"
                )

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=3)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def create(self, user: str, conv: str, reason: str, subject: str, actor: str = "system") -> str:
        return self.register(user, conv, reason, subject, actor).ticket_id

    def register(
        self, user: str, conv: str, reason: str, subject: str, actor: str = "system"
    ) -> TicketRegistration:
        """Read the state and reserve the single active ticket in the same transaction."""
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id,status FROM ticket WHERE user_id=? AND conv_id=? AND status!='resolved'",
                (user, conv),
            ).fetchone()
            if existing:
                return TicketRegistration(existing["id"], existing["status"], created=False)
            ticket_id = uuid4().hex
            now = datetime.now(timezone.utc).isoformat()
            db.execute(
                "INSERT INTO ticket VALUES (?, ?, ?, ?, ?, 'open', 1, ?)",
                (ticket_id, user, conv, reason, subject[:256], now),
            )
            db.execute(
                "INSERT INTO ticket_event VALUES (?, 1, 'open', ?, ?)",
                (ticket_id, now, actor[:128]),
            )
            return TicketRegistration(ticket_id, "open", created=True)

    def queue(self, status: str, limit: int, offset: int):
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM ticket WHERE status=? ORDER BY created_at, id LIMIT ? OFFSET ?",
                (status, limit, offset),
            )
            return [dict(row) for row in rows]

    def get(self, ticket_id: str, user: str | None = None):
        with self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM ticket WHERE id=?", (ticket_id,)).fetchone()
            if row is None or (user is not None and row["user_id"] != user):
                raise KeyError(ticket_id)
            events = db.execute(
                "SELECT status, version, at, actor FROM ticket_event "
                "WHERE ticket_id=? ORDER BY version",
                (ticket_id,),
            )
            return {**dict(row), "events": [dict(event) for event in events]}

    def change(self, ticket_id: str, version: int, status: str, actor: str = "admin"):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM ticket WHERE id=?", (ticket_id,)).fetchone()
            if not row:
                raise KeyError(ticket_id)
            if self.transitions.get(row["status"]) != status:
                raise Conflict()
            changed = db.execute(
                "UPDATE ticket SET status=?, version=version+1 WHERE id=? AND version=?",
                (status, ticket_id, version),
            )
            if not changed.rowcount:
                raise Conflict()
            db.execute(
                "INSERT INTO ticket_event VALUES (?, ?, ?, ?, ?)",
                (
                    ticket_id,
                    version + 1,
                    status,
                    datetime.now(timezone.utc).isoformat(),
                    actor[:128],
                ),
            )
            return {"id": ticket_id, "status": status, "version": version + 1}
