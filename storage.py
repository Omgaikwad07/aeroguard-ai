"""Run-scoped SQLite persistence and retrieval; no security decisions are made here."""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Iterator


SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry (
    run_id TEXT NOT NULL,
    telemetry_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    latitude REAL NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude REAL NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    altitude_m REAL NOT NULL CHECK (altitude_m >= 0),
    battery_pct REAL NOT NULL CHECK (battery_pct BETWEEN 0 AND 100),
    heading_deg REAL NOT NULL CHECK (heading_deg >= 0 AND heading_deg < 360),
    zone TEXT NOT NULL CHECK (zone IN (
        'MAIN_GATE', 'PARKING', 'GARAGE', 'RESTRICTED_GATE', 'RESTRICTED_STORAGE', 'UNKNOWN'
    )),
    PRIMARY KEY (run_id, telemetry_id)
);

CREATE TABLE IF NOT EXISTS frames (
    run_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    telemetry_id INTEGER,
    source TEXT NOT NULL CHECK (source IN ('PRESET', 'CUSTOM')),
    description TEXT NOT NULL,
    detections_json TEXT NOT NULL
        CHECK (json_valid(detections_json) AND json_type(detections_json) = 'array'),
    PRIMARY KEY (run_id, frame_id),
    FOREIGN KEY (run_id, telemetry_id) REFERENCES telemetry (run_id, telemetry_id)
);

CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    event_id INTEGER NOT NULL,
    object_id TEXT NOT NULL,
    object_type TEXT NOT NULL CHECK (object_type IN (
        'PERSON', 'TRUCK', 'CAR', 'MOTORCYCLE', 'OTHER'
    )),
    label TEXT NOT NULL,
    zone TEXT NOT NULL CHECK (zone IN (
        'MAIN_GATE', 'PARKING', 'GARAGE', 'RESTRICTED_GATE', 'RESTRICTED_STORAGE', 'UNKNOWN'
    )),
    authorized INTEGER CHECK (authorized IN (0, 1)),
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    first_frame_id INTEGER NOT NULL,
    last_frame_id INTEGER NOT NULL,
    observation_count INTEGER NOT NULL CHECK (observation_count > 0),
    entry_confirmed INTEGER NOT NULL CHECK (entry_confirmed IN (0, 1)),
    exit_confirmed INTEGER NOT NULL CHECK (exit_confirmed IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED')),
    end_reason TEXT CHECK (end_reason IN (
        'EXIT', 'ZONE_CHANGE', 'OBSERVATION_GAP', 'SESSION_END'
    )),
    PRIMARY KEY (run_id, event_id),
    FOREIGN KEY (run_id, first_frame_id) REFERENCES frames (run_id, frame_id),
    FOREIGN KEY (run_id, last_frame_id) REFERENCES frames (run_id, frame_id),
    CHECK (first_seen_at <= last_seen_at),
    CHECK ((status = 'OPEN' AND end_reason IS NULL)
        OR (status = 'CLOSED' AND end_reason IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS alerts (
    run_id TEXT NOT NULL,
    alert_id INTEGER NOT NULL,
    event_id INTEGER NOT NULL,
    rule_id TEXT NOT NULL CHECK (rule_id IN (
        'AFTER_HOURS_LOITERING', 'UNAUTHORIZED_RESTRICTED_AFTER_HOURS'
    )),
    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH')),
    timestamp TEXT NOT NULL,
    trigger_frame_id INTEGER NOT NULL,
    message TEXT NOT NULL,
    reason TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    evidence_frame_ids_json TEXT NOT NULL CHECK (
        json_valid(evidence_frame_ids_json) AND json_type(evidence_frame_ids_json) = 'array'
    ),
    PRIMARY KEY (run_id, alert_id),
    FOREIGN KEY (run_id, event_id) REFERENCES events (run_id, event_id),
    FOREIGN KEY (run_id, trigger_frame_id) REFERENCES frames (run_id, frame_id),
    UNIQUE (run_id, event_id, rule_id)
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run_timestamp ON telemetry (run_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_run_timestamp ON frames (run_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_run_object_time ON events (run_id, object_id, first_seen_at);
CREATE INDEX IF NOT EXISTS idx_events_run_type_time ON events (run_id, object_type, first_seen_at);
CREATE INDEX IF NOT EXISTS idx_alerts_run_timestamp ON alerts (run_id, timestamp);
"""

FRAME_SELECT = """
    SELECT f.*, COALESCE(t.zone, 'UNKNOWN') AS zone
    FROM frames AS f
    LEFT JOIN telemetry AS t
        ON t.run_id = f.run_id AND t.telemetry_id = f.telemetry_id
"""

EVENT_FIELDS = (
    "object_id", "object_type", "label", "zone", "authorized",
    "first_seen_at", "last_seen_at", "first_frame_id", "last_frame_id",
    "observation_count", "entry_confirmed", "exit_confirmed", "status", "end_reason",
)


def _validate_timestamp(timestamp: str) -> None:
    """Require canonical UTC so text comparison is also chronological comparison."""
    if not isinstance(timestamp, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", timestamp
    ):
        raise ValueError("Timestamps must use UTC YYYY-MM-DDTHH:MM:SS.sssZ format")
    datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%S.%fZ")


def _encode_list(value: list) -> str:
    if not isinstance(value, list):
        raise TypeError("JSON array fields must be Python lists")
    return json.dumps(value, allow_nan=False)


def _decode(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    record = dict(row)
    for stored, public in (
        ("detections_json", "detections"),
        ("evidence_frame_ids_json", "evidence_frame_ids"),
    ):
        if stored in record:
            record[public] = json.loads(record.pop(stored))
    for field in ("authorized", "entry_confirmed", "exit_confirmed"):
        if field in record and record[field] is not None:
            record[field] = bool(record[field])
    return record


class Storage:
    """Own one connection per session. IDs are supplied by the caller within each run.

    Writes autocommit unless enclosed in transaction(). Instances retain SQLite's
    default same-thread restriction; share neither instances nor connections across users.
    """

    def __init__(self, database_path: str | Path = ":memory:") -> None:
        self._connection = sqlite3.connect(database_path, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            # Fail during setup if SQLite lacks the JSON functions our queries need.
            self._connection.execute(
                "SELECT json_valid('[]'), json_array_length('[]'), "
                "json_extract(value, '$.object_id') FROM json_each('[{}]')"
            ).fetchone()
            self._connection.executescript(SCHEMA)
        except sqlite3.Error:
            self._connection.close()
            raise

    def close(self) -> None:
        """Close the connection; any uncommitted transaction is discarded."""
        self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit grouped writes on success, or roll them back on an escaping error.

        Nested transactions are rejected to avoid accidentally committing a caller's work.
        """
        if self._connection.in_transaction:
            raise RuntimeError("Nested transactions are not supported")
        self._connection.execute("BEGIN")
        try:
            yield
            self._connection.commit()
        except BaseException:
            # Cleanup only: always propagate the original failure to the caller.
            self._connection.rollback()
            raise

    def insert_telemetry(self, run_id: str, record: dict) -> None:
        """Store raw telemetry; this does not match telemetry to a frame."""
        _validate_timestamp(record["timestamp"])
        self._connection.execute("""
            INSERT INTO telemetry VALUES (
                :run_id, :telemetry_id, :timestamp, :latitude, :longitude,
                :altitude_m, :battery_pct, :heading_deg, :zone
            )
        """, {**record, "run_id": run_id})

    def insert_frame(self, run_id: str, record: dict) -> None:
        """Store detections as JSON, using only the telemetry link supplied by the caller."""
        _validate_timestamp(record["timestamp"])
        self._connection.execute("""
            INSERT INTO frames VALUES (
                :run_id, :frame_id, :timestamp, :telemetry_id,
                :source, :description, :detections_json
            )
        """, {
            **record, "run_id": run_id,
            "telemetry_id": record.get("telemetry_id"),
            "detections_json": _encode_list(record["detections"]),
        })

    def insert_event(self, run_id: str, record: dict) -> None:
        """Store a caller-constructed visit; do not infer or consolidate observations."""
        _validate_timestamp(record["first_seen_at"])
        _validate_timestamp(record["last_seen_at"])
        self._connection.execute("""
            INSERT INTO events VALUES (
                :run_id, :event_id, :object_id, :object_type, :label, :zone,
                :authorized, :first_seen_at, :last_seen_at, :first_frame_id,
                :last_frame_id, :observation_count, :entry_confirmed,
                :exit_confirmed, :status, :end_reason
            )
        """, {**record, "run_id": run_id})

    def update_event(self, run_id: str, event_id: int, changes: dict) -> bool:
        """Update selected fields; return False if the event does not exist."""
        if not changes or set(changes) - set(EVENT_FIELDS):
            raise ValueError("Provide nonempty event changes without IDs or unknown fields")
        for field in ("first_seen_at", "last_seen_at"):
            if field in changes:
                _validate_timestamp(changes[field])
        # Column names come only from the fixed allowlist, never from arbitrary SQL.
        fields = [field for field in EVENT_FIELDS if field in changes]
        assignments = ", ".join(f"{field} = ?" for field in fields)
        cursor = self._connection.execute(
            f"UPDATE events SET {assignments} WHERE run_id = ? AND event_id = ?",
            [changes[field] for field in fields] + [run_id, event_id],
        )
        return cursor.rowcount == 1

    def insert_alert(self, run_id: str, record: dict) -> bool:
        """Return True for an insert, False for an existing event/rule alert.

        Other integrity errors propagate. A duplicate leaves the original alert unchanged.
        """
        _validate_timestamp(record["timestamp"])
        evidence = record["evidence_frame_ids"]
        encoded_evidence = _encode_list(evidence)
        if any(type(frame_id) is not int for frame_id in evidence):
            raise ValueError("Evidence frame IDs must be integers")
        cursor = self._connection.execute("""
            INSERT INTO alerts VALUES (
                :run_id, :alert_id, :event_id, :rule_id, :severity, :timestamp,
                :trigger_frame_id, :message, :reason, :recommendation,
                :evidence_frame_ids_json
            )
            ON CONFLICT (run_id, event_id, rule_id) DO NOTHING
        """, {**record, "run_id": run_id, "evidence_frame_ids_json": encoded_evidence})
        if cursor.rowcount == 1:
            return True
        # DO NOTHING skips FK checks for the discarded row. Reject unrelated errors
        # even when the event/rule combination already exists.
        trigger_exists = self._connection.execute(
            "SELECT 1 FROM frames WHERE run_id = ? AND frame_id = ?",
            (run_id, record["trigger_frame_id"]),
        ).fetchone()
        if trigger_exists is None:
            raise sqlite3.IntegrityError("Alert trigger frame does not exist in this run")
        conflicting_id = self._connection.execute("""
            SELECT 1 FROM alerts WHERE run_id = ? AND alert_id = ?
                AND (event_id != ? OR rule_id != ?)
        """, (run_id, record["alert_id"], record["event_id"], record["rule_id"])).fetchone()
        if conflicting_id is not None:
            raise sqlite3.IntegrityError("Alert ID already belongs to another event/rule")
        return False

    def get_frame(self, run_id: str, frame_id: int) -> dict | None:
        """Return a frame with decoded detections and its effective monitoring zone."""
        return _decode(self._connection.execute(
            FRAME_SELECT + " WHERE f.run_id = ? AND f.frame_id = ?", (run_id, frame_id)
        ).fetchone())

    def get_event(self, run_id: str, event_id: int) -> dict | None:
        """Return a visit with boolean authorization, or None when absent."""
        return _decode(self._connection.execute(
            "SELECT * FROM events WHERE run_id = ? AND event_id = ?", (run_id, event_id)
        ).fetchone())

    def get_latest_frame(self, run_id: str) -> dict | None:
        """Return the latest stored frame for submission-order validation."""
        return _decode(self._connection.execute(
            FRAME_SELECT + " WHERE f.run_id = ? ORDER BY f.timestamp DESC, f.frame_id DESC LIMIT 1",
            (run_id,),
        ).fetchone())

    def get_next_telemetry_id(self, run_id: str) -> int:
        """Allocate the next telemetry identity within this run's serialized writer."""
        return self._connection.execute(
            "SELECT COALESCE(MAX(telemetry_id), 0) + 1 FROM telemetry WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

    def get_next_event_id(self, run_id: str) -> int:
        """Choose the next run-local ID; call inside the transaction that inserts it."""
        return self._connection.execute(
            "SELECT COALESCE(MAX(event_id), 0) + 1 FROM events WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

    def get_next_alert_id(self, run_id: str) -> int:
        """Choose the next run-local ID; call inside the transaction that inserts it."""
        return self._connection.execute(
            "SELECT COALESCE(MAX(alert_id), 0) + 1 FROM alerts WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

    def get_telemetry(self, run_id: str, telemetry_id: int) -> dict | None:
        """Return one raw telemetry record, or None when absent."""
        return _decode(self._connection.execute(
            "SELECT * FROM telemetry WHERE run_id = ? AND telemetry_id = ?",
            (run_id, telemetry_id),
        ).fetchone())

    def get_latest_telemetry(self, run_id: str, timestamp: str) -> dict | None:
        """Return the latest sample at or before timestamp, without a freshness policy."""
        _validate_timestamp(timestamp)
        return _decode(self._connection.execute("""
            SELECT * FROM telemetry WHERE run_id = ? AND timestamp <= ?
            ORDER BY timestamp DESC, telemetry_id DESC LIMIT 1
        """, (run_id, timestamp)).fetchone())

    @staticmethod
    def _add_filters(clauses: list, values: list, filters: dict) -> None:
        for column, value in filters.items():
            if value is not None:
                clauses.append(f"{column} = ?")
                values.append(value)

    @staticmethod
    def _add_time_range(
        clauses: list, values: list, column: str, start: str | None, end: str | None,
    ) -> None:
        for bound, operator in ((start, ">="), (end, "<=")):
            if bound is not None:
                _validate_timestamp(bound)
                clauses.append(f"{column} {operator} ?")
                values.append(bound)
        if start is not None and end is not None and start > end:
            raise ValueError("Start timestamp must not be after end timestamp")

    def _query(
        self, sql: str, clauses: list, values: list, order: str,
        limit: int | None, offset: int,
    ) -> list[dict]:
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Limit must be a nonnegative integer or None")
        if type(offset) is not int or offset < 0:
            raise ValueError("Offset must be a nonnegative integer")
        sql += " WHERE " + " AND ".join(clauses)
        sql += f" ORDER BY {order} LIMIT ? OFFSET ?"
        rows = self._connection.execute(sql, values + [-1 if limit is None else limit, offset])
        return [_decode(row) for row in rows]

    def query_frames(
        self, run_id: str, *, start_timestamp: str | None = None,
        end_timestamp: str | None = None, object_id: str | None = None,
        object_type: str | None = None, zone: str | None = None,
        limit: int | None = 100, offset: int = 0,
    ) -> list[dict]:
        """Search frames in time order; ID and type must match the same JSON detection."""
        clauses, values = ["f.run_id = ?"], [run_id]
        self._add_time_range(clauses, values, "f.timestamp", start_timestamp, end_timestamp)
        self._add_filters(clauses, values, {"COALESCE(t.zone, 'UNKNOWN')": zone})
        detection_clauses, detection_values = [], []
        self._add_filters(detection_clauses, detection_values, {
            "json_extract(d.value, '$.object_id')": object_id,
            "json_extract(d.value, '$.object_type')": object_type,
        })
        if detection_clauses:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(f.detections_json) AS d WHERE "
                + " AND ".join(detection_clauses) + ")"
            )
            values.extend(detection_values)
        return self._query(FRAME_SELECT, clauses, values, "f.timestamp, f.frame_id", limit, offset)

    def query_events(
        self, run_id: str, *, object_id: str | None = None,
        object_type: str | None = None, zone: str | None = None,
        status: str | None = None, start_timestamp: str | None = None,
        end_timestamp: str | None = None, limit: int | None = 100, offset: int = 0,
    ) -> list[dict]:
        """Search visits, with inclusive timestamp bounds on first_seen_at."""
        clauses, values = ["run_id = ?"], [run_id]
        self._add_filters(clauses, values, {
            "object_id": object_id, "object_type": object_type, "zone": zone, "status": status,
        })
        self._add_time_range(clauses, values, "first_seen_at", start_timestamp, end_timestamp)
        return self._query(
            "SELECT * FROM events", clauses, values, "first_seen_at, event_id", limit, offset
        )

    def get_open_events(self, run_id: str) -> list[dict]:
        """Return all open visits in chronological order."""
        return self.query_events(run_id, status="OPEN", limit=None)

    def get_object_history(self, run_id: str, object_id: str) -> list[dict]:
        """Return all visits for an exact object ID, preserving separate event records."""
        return self.query_events(run_id, object_id=object_id, limit=None)

    def get_alerts(
        self, run_id: str, *, event_id: int | None = None,
        object_id: str | None = None, rule_id: str | None = None,
        severity: str | None = None, start_timestamp: str | None = None,
        end_timestamp: str | None = None, limit: int | None = 100, offset: int = 0,
    ) -> list[dict]:
        """Search alerts with decoded evidence IDs and optional event-object filtering."""
        clauses, values = ["a.run_id = ?"], [run_id]
        self._add_filters(clauses, values, {
            "a.event_id": event_id, "e.object_id": object_id,
            "a.rule_id": rule_id, "a.severity": severity,
        })
        self._add_time_range(clauses, values, "a.timestamp", start_timestamp, end_timestamp)
        return self._query("""
            SELECT a.* FROM alerts AS a JOIN events AS e
                ON e.run_id = a.run_id AND e.event_id = a.event_id
        """, clauses, values, "a.timestamp, a.alert_id", limit, offset)

    def get_event_evidence(self, run_id: str, event_id: int) -> list[dict]:
        """Return all frames within a visit's bounds matching its object and zone."""
        event = self.get_event(run_id, event_id)
        if event is None:
            return []
        frames = self.query_frames(
            run_id, start_timestamp=event["first_seen_at"], end_timestamp=event["last_seen_at"],
            object_id=event["object_id"], zone=event["zone"], limit=None,
        )
        # Frame IDs break ties when multiple observations share the same timestamp.
        first = (event["first_seen_at"], event["first_frame_id"])
        last = (event["last_seen_at"], event["last_frame_id"])
        return [frame for frame in frames if first <= (frame["timestamp"], frame["frame_id"]) <= last]

    def get_session_statistics(self, run_id: str) -> dict:
        """Calculate complete run counts directly from tables, without pagination."""
        counts = self._connection.execute("""
            SELECT
                (SELECT COUNT(*) FROM frames WHERE run_id = :run_id) AS frame_count,
                (SELECT COUNT(*) FROM telemetry WHERE run_id = :run_id) AS telemetry_count,
                (SELECT COALESCE(SUM(json_array_length(detections_json)), 0)
                    FROM frames WHERE run_id = :run_id) AS raw_detection_count,
                (SELECT COUNT(*) FROM events WHERE run_id = :run_id) AS event_count,
                (SELECT COUNT(DISTINCT object_id) FROM events
                    WHERE run_id = :run_id) AS unique_object_count,
                (SELECT COUNT(*) FROM alerts WHERE run_id = :run_id) AS alert_count,
                (SELECT COUNT(*) FROM frames
                    WHERE run_id = :run_id AND telemetry_id IS NULL) AS unmatched_telemetry_frame_count
        """, {"run_id": run_id}).fetchone()
        statistics = dict(counts)
        entries = self._connection.execute("""
            SELECT object_id, SUM(entry_confirmed) AS count
            FROM events WHERE run_id = ? GROUP BY object_id ORDER BY object_id
        """, (run_id,))
        statistics["confirmed_entries_by_object"] = {row["object_id"]: row["count"] for row in entries}
        return statistics
