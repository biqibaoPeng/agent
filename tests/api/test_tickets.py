import sqlite3
from pathlib import Path

from echomind.support.tickets import TicketRegistration, TicketStore


def test_registration_reports_the_committed_state_and_never_fakes_a_new_request(tmp_path):
    store = TicketStore(tmp_path / "queue.sqlite3")
    created = store.register("u", "c", "requested", "快递一直没到")
    assert created.created and created.status == "open"
    again = store.register("u", "c", "requested", "再转人工")
    assert again == TicketRegistration(created.ticket_id, "open", False)
    store.change(created.ticket_id, 1, "in_progress", actor="ops")
    ongoing = store.register("u", "c", "requested", "再转人工")
    assert ongoing == TicketRegistration(created.ticket_id, "in_progress", False)
    assert len(store.get(created.ticket_id, "u")["events"]) == 2
    store.change(created.ticket_id, 2, "resolved", actor="ops")
    other = store.register("u", "c", "requested", "新问题")
    assert other.created and other.ticket_id != created.ticket_id and other.status == "open"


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
