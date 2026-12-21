import sqlite3
from pathlib import Path

from tools.tickets import TicketStore


def test_ticket_event_actor_and_legacy_schema_migration(tmp_path: Path):
    path = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE ticket (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, conv_id TEXT NOT NULL,
            reason TEXT NOT NULL, subject TEXT NOT NULL, status TEXT NOT NULL,
            version INTEGER NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE ticket_event (
            ticket_id TEXT, version INTEGER NOT NULL, status TEXT NOT NULL,
            at TEXT NOT NULL, PRIMARY KEY(ticket_id, version)
        );
        """
    )
    db.close()

    store = TicketStore(path)
    ticket_id = store.create("u", "c", "requested", "需要人工")
    store.change(ticket_id, 1, "in_progress", actor="ops")
    events = store.get(ticket_id)["events"]
    assert [event["actor"] for event in events] == ["system", "ops"]
