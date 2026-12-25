"""Fixture, storage, deterministic security and offline agent integration tests."""

from datetime import datetime, timedelta, timezone
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfoNotFoundError

from storage import Storage
from engine import (
    build_agent_graph, build_agent_tools, run_agent,
    end_session, fuse_frame, ingest_telemetry, process_frame, run_scenario,
    validate_frame, validate_telemetry,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph


def load_scenarios() -> dict:
    with Path(__file__).with_name("scenarios.json").open(encoding="utf-8") as file:
        return json.load(file)


class ProjectSetupTests(unittest.TestCase):
    def test_initial_modules_import(self) -> None:
        for module_name in ("app", "engine", "storage"):
            with self.subTest(module=module_name):
                importlib.import_module(module_name)

    def test_scenarios_is_valid_json(self) -> None:
        data = load_scenarios()
        self.assertIsInstance(data, dict)
        self.assertEqual(set(data), {"config", "scenarios"})
        self.assertIsInstance(data["scenarios"], list)


class ScenarioFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = load_scenarios()
        cls.config = data["config"]
        cls.scenarios = data["scenarios"]

    def assert_fields(self, record: dict, field_types: dict) -> None:
        self.assertIsInstance(record, dict)
        self.assertEqual(set(record), set(field_types))
        for field, field_type in field_types.items():
            # Exact types prevent JSON booleans from passing as integer IDs.
            self.assertIs(type(record[field]), field_type, field)
            if field_type is str:
                self.assertTrue(record[field].strip(), field)

    def parse_timestamp(self, value: str) -> datetime:
        self.assertIsInstance(value, str)
        self.assertRegex(value, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    def assert_frame_references(self, references: list, frame_ids: set) -> None:
        self.assertIsInstance(references, list)
        self.assertEqual(len(references), len(set(references)))
        for frame_id in references:
            self.assertIs(type(frame_id), int)
            self.assertIn(frame_id, frame_ids)

    def test_global_configuration(self) -> None:
        self.assertEqual(self.config, {
            "property_timezone": "Asia/Kolkata",
            "simulated_local_date": "2026-12-24",
            "after_hours_start": "22:00",
            "after_hours_end": "06:00",
            "frame_interval_seconds": 15,
            "loitering_threshold_seconds": 60,
            "max_continuous_observation_gap_seconds": 20,
            "telemetry_matching_tolerance_seconds": 2,
            "restricted_zones": ["RESTRICTED_GATE", "RESTRICTED_STORAGE"],
        })

    def test_three_unique_scenarios(self) -> None:
        self.assertEqual(len(self.scenarios), 3)
        self.assertEqual({s["scenario_id"] for s in self.scenarios}, {
            "normal_day_patrol",
            "midnight_loitering_repeat_vehicle",
            "industrial_perimeter_breach",
        })

    def test_required_fields_and_types(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                self.assert_fields(scenario, {
                    "scenario_id": str, "name": str, "description": str,
                    "telemetry": list, "frames": list, "expected": dict,
                })
                for frame in scenario["frames"]:
                    self.assert_fields(frame, {
                        "frame_id": int, "timestamp": str, "source": str,
                        "description": str, "detections": list,
                    })
                    for detection in frame["detections"]:
                        self.assertIn(type(detection["authorized"]), (bool, type(None)))
                        self.assert_fields(detection, {
                            "object_id": str, "object_type": str, "label": str,
                            "action": str, "authorized": type(detection["authorized"]),
                        })
                for record in scenario["telemetry"]:
                    numeric_fields = ("latitude", "longitude", "altitude_m", "battery_pct", "heading_deg")
                    self.assertEqual(set(record), {
                        "telemetry_id", "timestamp", "zone", *numeric_fields,
                    })
                    self.assertIs(type(record["telemetry_id"]), int)
                    self.assertIsInstance(record["timestamp"], str)
                    self.assertIsInstance(record["zone"], str)
                    for field in numeric_fields:
                        self.assertIn(type(record[field]), (int, float))
                        self.assertTrue(math.isfinite(record[field]))
                    self.assertTrue(-90 <= record["latitude"] <= 90)
                    self.assertTrue(-180 <= record["longitude"] <= 180)
                    self.assertGreaterEqual(record["altitude_m"], 0)
                    self.assertTrue(0 <= record["battery_pct"] <= 100)
                    self.assertTrue(0 <= record["heading_deg"] < 360)
                expected = scenario["expected"]
                self.assert_fields(expected, {
                    "frame_count": int, "raw_detection_count": int,
                    "event_count": int, "alert_count": int,
                    "telemetry_warning_count": int,
                    "confirmed_entries_by_object": dict,
                    "unmatched_telemetry_frame_ids": list,
                    "alerts": list, "frame_search_checks": list,
                })
                for field in ("frame_count", "raw_detection_count", "event_count", "alert_count", "telemetry_warning_count"):
                    self.assertGreaterEqual(expected[field], 0)
                for object_id, count in expected["confirmed_entries_by_object"].items():
                    self.assertIsInstance(object_id, str)
                    self.assertIs(type(count), int)
                    self.assertGreater(count, 0)

    def test_unique_sequential_identifiers(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                frame_ids = [f["frame_id"] for f in scenario["frames"]]
                self.assertEqual(frame_ids, list(range(1, len(frame_ids) + 1)))
                telemetry_ids = [t["telemetry_id"] for t in scenario["telemetry"]]
                self.assertEqual(len(telemetry_ids), len(set(telemetry_ids)))
                for frame in scenario["frames"]:
                    object_ids = [d["object_id"] for d in frame["detections"]]
                    self.assertEqual(len(object_ids), len(set(object_ids)))

    def test_timestamps_and_local_timelines(self) -> None:
        local_starts = {
            "normal_day_patrol": "12:00:00",
            "midnight_loitering_repeat_vehicle": "00:01:00",
            "industrial_perimeter_breach": "23:10:00",
        }
        # Asia/Kolkata is UTC+05:30 on this fixture date; no timezone package needed.
        local_timezone = timezone(timedelta(hours=5, minutes=30))
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                for records in (scenario["frames"], scenario["telemetry"]):
                    timestamps = [self.parse_timestamp(r["timestamp"]) for r in records]
                    self.assertEqual(timestamps, sorted(set(timestamps)))
                start = datetime.fromisoformat(
                    self.config["simulated_local_date"] + "T" + local_starts[scenario["scenario_id"]]
                ).replace(tzinfo=local_timezone)
                for index, frame in enumerate(scenario["frames"]):
                    self.assertEqual(
                        self.parse_timestamp(frame["timestamp"]).astimezone(local_timezone),
                        start + timedelta(seconds=index * self.config["frame_interval_seconds"]),
                    )

    def test_enum_values_and_stable_object_metadata(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                identities = {}
                for record in scenario["telemetry"]:
                    self.assertIn(record["zone"], {"MAIN_GATE", *self.config["restricted_zones"]})
                for frame in scenario["frames"]:
                    self.assertEqual(frame["source"], "PRESET")
                    for detection in frame["detections"]:
                        self.assertIn(detection["action"], {"ENTER", "PRESENT", "EXIT"})
                        self.assertIn(detection["object_type"], {"PERSON", "TRUCK", "CAR", "MOTORCYCLE", "OTHER"})
                        metadata = (detection["object_type"], detection["label"], detection["authorized"])
                        previous = identities.setdefault(detection["object_id"], metadata)
                        self.assertEqual(metadata, previous)

    def test_input_counts_match_ground_truth(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                expected = scenario["expected"]
                self.assertEqual(len(scenario["frames"]), expected["frame_count"])
                self.assertEqual(sum(len(f["detections"]) for f in scenario["frames"]), expected["raw_detection_count"])
                # These compare ground-truth fields only, not generated engine output.
                self.assertEqual(len(expected["alerts"]), expected["alert_count"])
                self.assertEqual(len(expected["unmatched_telemetry_frame_ids"]), expected["telemetry_warning_count"])
                entries = {}
                for frame in scenario["frames"]:
                    for detection in frame["detections"]:
                        if detection["action"] == "ENTER":
                            object_id = detection["object_id"]
                            entries[object_id] = entries.get(object_id, 0) + 1
                self.assertEqual(entries, expected["confirmed_entries_by_object"])

    def test_ground_truth_evidence_references(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                frames = {f["frame_id"]: f for f in scenario["frames"]}
                expected = scenario["expected"]
                self.assert_frame_references(expected["unmatched_telemetry_frame_ids"], set(frames))
                for alert in expected["alerts"]:
                    self.assert_fields(alert, {
                        "rule_id": str, "object_id": str, "zone": str,
                        "severity": str, "trigger_frame_id": int,
                        "trigger_timestamp": str, "evidence_frame_ids": list,
                    })
                    self.assertIn(alert["rule_id"], {"AFTER_HOURS_LOITERING", "UNAUTHORIZED_RESTRICTED_AFTER_HOURS"})
                    self.assertIn(alert["zone"], {"MAIN_GATE", *self.config["restricted_zones"]})
                    self.assertEqual(alert["severity"], "HIGH")
                    trigger = alert["trigger_frame_id"]
                    self.assertIn(trigger, frames)
                    self.parse_timestamp(alert["trigger_timestamp"])
                    self.assertEqual(alert["trigger_timestamp"], frames[trigger]["timestamp"])
                    self.assert_frame_references(alert["evidence_frame_ids"], set(frames))
                    self.assertIn(trigger, alert["evidence_frame_ids"])
                    for frame_id in alert["evidence_frame_ids"]:
                        self.assertLessEqual(frame_id, trigger)
                        self.assertIn(alert["object_id"], {d["object_id"] for d in frames[frame_id]["detections"]})

    def test_telemetry_coverage_and_intentional_missing_record(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                is_breach = scenario["scenario_id"] == "industrial_perimeter_breach"
                frames = scenario["frames"]
                covered_frames = frames[:-1] if is_breach else frames
                self.assertEqual(
                    [t["timestamp"] for t in scenario["telemetry"]],
                    [f["timestamp"] for f in covered_frames],
                )
                expected_zones = ["RESTRICTED_STORAGE"] * 3 + ["MAIN_GATE"] * 2 if is_breach else ["MAIN_GATE"] * len(frames)
                self.assertEqual([t["zone"] for t in scenario["telemetry"]], expected_zones)
                self.assertEqual(scenario["expected"]["unmatched_telemetry_frame_ids"], [6] if is_breach else [])
                if is_breach:
                    self.assertEqual(len(scenario["telemetry"]), 5)
                    missing_time = self.parse_timestamp(frames[-1]["timestamp"])
                    nearest_gap = min(abs((missing_time - self.parse_timestamp(t["timestamp"])).total_seconds()) for t in scenario["telemetry"])
                    self.assertEqual(nearest_gap, 15)
                    self.assertGreater(nearest_gap, self.config["telemetry_matching_tolerance_seconds"])
                    self.assertEqual(frames[-1]["detections"][0]["object_id"], "T005")

    def test_frame_search_checks_match_raw_detections(self) -> None:
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario["scenario_id"]):
                self.assertTrue(scenario["expected"]["frame_search_checks"])
                for check in scenario["expected"]["frame_search_checks"]:
                    self.assert_fields(check, {"object_id": str, "expected_frame_ids": list})
                    self.assert_frame_references(check["expected_frame_ids"], {f["frame_id"] for f in scenario["frames"]})
                    matches = [f["frame_id"] for f in scenario["frames"] if any(d["object_id"] == check["object_id"] for d in f["detections"])]
                    self.assertTrue(matches)
                    self.assertEqual(matches, check["expected_frame_ids"])

    def test_authorization_preserves_null_true_and_false(self) -> None:
        authorizations = {
            "T001": True, "P001": None, "P002": None,
            "T003": False, "C001": True, "C002": None,
            "T004": False, "T005": False,
        }
        observed_ids = set()
        for scenario in self.scenarios:
            for frame in scenario["frames"]:
                for detection in frame["detections"]:
                    object_id = detection["object_id"]
                    observed_ids.add(object_id)
                    # Identity checks distinguish None (unknown) from False.
                    self.assertIs(detection["authorized"], authorizations[object_id])
        self.assertEqual(observed_ids, set(authorizations))


class StorageTests(unittest.TestCase):
    """Persistence tests with manual visits/alerts; these do not test security detection."""

    def setUp(self) -> None:
        self.storage = Storage()
        self.addCleanup(self.storage.close)
        self.run_id = "run-a"

    @staticmethod
    def timestamp(seconds: int = 0) -> str:
        start = datetime(2026, 12, 24, 6, 30, tzinfo=timezone.utc)
        return (start + timedelta(seconds=seconds)).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @staticmethod
    def detection(object_id: str = "T001", object_type: str = "TRUCK", authorized=None) -> dict:
        return {
            "object_id": object_id, "object_type": object_type,
            "label": "Simulated test object", "action": "PRESENT", "authorized": authorized,
        }

    def telemetry(self, telemetry_id: int = 1, seconds: int = 0, **changes) -> dict:
        return {
            "telemetry_id": telemetry_id, "timestamp": self.timestamp(seconds),
            "latitude": 18.5601, "longitude": 73.7901, "altitude_m": 30.0,
            "battery_pct": 95.0, "heading_deg": 90.0, "zone": "MAIN_GATE", **changes,
        }

    def frame(self, frame_id: int = 1, seconds: int = 0, **changes) -> dict:
        return {
            "frame_id": frame_id, "timestamp": self.timestamp(seconds), "source": "PRESET",
            "description": "Simulated test observation", "detections": [self.detection()],
            **changes,
        }

    def event(self, event_id: int = 1, **changes) -> dict:
        return {
            "event_id": event_id, "object_id": "T001", "object_type": "TRUCK",
            "label": "Simulated test truck", "zone": "UNKNOWN", "authorized": None,
            "first_seen_at": self.timestamp(), "last_seen_at": self.timestamp(),
            "first_frame_id": 1, "last_frame_id": 1, "observation_count": 1,
            "entry_confirmed": True, "exit_confirmed": False, "status": "OPEN",
            "end_reason": None, **changes,
        }

    def alert(self, alert_id: int = 1, **changes) -> dict:
        return {
            "alert_id": alert_id, "event_id": 1, "rule_id": "AFTER_HOURS_LOITERING",
            "severity": "HIGH", "timestamp": self.timestamp(), "trigger_frame_id": 1,
            "message": "Manually constructed storage test alert",
            "reason": "Tests persistence only", "recommendation": "Review test evidence",
            "evidence_frame_ids": [1], **changes,
        }

    def insert_manual_visit(self, run_id: str | None = None) -> None:
        run_id = self.run_id if run_id is None else run_id
        self.storage.insert_frame(run_id, self.frame())
        self.storage.insert_event(run_id, self.event())

    def test_initialization_tables_indexes_and_json_support(self) -> None:
        # Schema inspection stays in tests; there is no public SQL execution API.
        connection = self.storage._connection
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        self.assertEqual({row[0] for row in tables}, {"telemetry", "frames", "events", "alerts"})
        self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        indexes = {
            "idx_telemetry_run_timestamp": ["run_id", "timestamp"],
            "idx_frames_run_timestamp": ["run_id", "timestamp"],
            "idx_events_run_object_time": ["run_id", "object_id", "first_seen_at"],
            "idx_events_run_type_time": ["run_id", "object_type", "first_seen_at"],
            "idx_alerts_run_timestamp": ["run_id", "timestamp"],
        }
        for name, columns in indexes.items():
            rows = connection.execute("SELECT name FROM pragma_index_info(?)", (name,))
            self.assertEqual([row[0] for row in rows], columns)
        row = connection.execute("""
            SELECT json_valid(?), json_array_length(?), json_extract(value, '$.object_id')
            FROM json_each(?)
        """, ('[]', '[1,2]', '[{"object_id":"T001"}]')).fetchone()
        self.assertEqual(tuple(row), (1, 2, "T001"))

    def test_foreign_keys_reject_missing_and_cross_run_parents(self) -> None:
        self.storage.insert_telemetry("other-run", self.telemetry())
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.insert_frame(self.run_id, self.frame(telemetry_id=1))
        self.storage.insert_frame(self.run_id, self.frame())
        self.storage.insert_frame("other-run", self.frame(2))
        for changes in ({"first_frame_id": 2}, {"last_frame_id": 2}):
            with self.subTest(changes=changes), self.assertRaises(sqlite3.IntegrityError):
                self.storage.insert_event(self.run_id, self.event(**changes))
        self.storage.insert_event(self.run_id, self.event())
        self.storage.insert_event("other-run", self.event(2, first_frame_id=2, last_frame_id=2))
        for changes in ({"event_id": 2}, {"trigger_frame_id": 2}):
            with self.subTest(changes=changes), self.assertRaises(sqlite3.IntegrityError):
                self.storage.insert_alert(self.run_id, self.alert(**changes))

    def test_telemetry_round_trip(self) -> None:
        record = self.telemetry()
        self.storage.insert_telemetry(self.run_id, record)
        self.assertEqual(self.storage.get_telemetry(self.run_id, 1), {**record, "run_id": self.run_id})
        self.assertIsNone(self.storage.get_telemetry(self.run_id, 99))
        self.assertIsNone(self.storage.get_telemetry("other-run", 1))

    def test_frame_round_trip_decodes_json_and_booleans(self) -> None:
        self.storage.insert_telemetry(self.run_id, self.telemetry())
        detections = [
            self.detection("T001", authorized=True),
            self.detection("T002", authorized=False),
            self.detection("T003", authorized=None),
        ]
        original = self.frame(telemetry_id=1, source="CUSTOM", detections=detections)
        self.storage.insert_frame(self.run_id, original)
        result = self.storage.get_frame(self.run_id, 1)
        self.assertEqual(result, {**original, "run_id": self.run_id, "zone": "MAIN_GATE"})
        for detection, authorization in zip(result["detections"], (True, False, None)):
            self.assertIs(detection["authorized"], authorization)
        self.assertNotIn("detections_json", result)
        self.assertNotIn("detections_json", original)
        self.assertIsNone(self.storage.get_frame(self.run_id, 99))

    def test_frame_search_uses_exact_object_id(self) -> None:
        for frame_id, object_id in enumerate(("T001", "T0010", "XT001"), start=1):
            self.storage.insert_frame(self.run_id, self.frame(frame_id, detections=[self.detection(object_id)]))
        rows = self.storage.query_frames(self.run_id, object_id="T001")
        self.assertEqual([row["frame_id"] for row in rows], [1])
        self.assertEqual(self.storage.query_frames(self.run_id, object_id="T001' OR 1=1 --"), [])

    def test_frame_id_and_type_must_match_same_detection(self) -> None:
        self.storage.insert_frame(self.run_id, self.frame(detections=[
            self.detection("T001", "CAR"), self.detection("T002", "TRUCK"),
        ]))
        self.assertEqual(self.storage.query_frames(self.run_id, object_id="T001", object_type="TRUCK"), [])
        self.assertEqual(len(self.storage.query_frames(self.run_id, object_id="T001", object_type="CAR")), 1)
        self.assertEqual(len(self.storage.query_frames(self.run_id, object_type="TRUCK")), 1)

    def test_frame_time_range_is_inclusive_and_ordered(self) -> None:
        for frame_id, seconds in ((3, 30), (1, 0), (2, 15)):
            self.storage.insert_frame(self.run_id, self.frame(frame_id, seconds))
        rows = self.storage.query_frames(
            self.run_id, start_timestamp=self.timestamp(15), end_timestamp=self.timestamp(30),
        )
        self.assertEqual([row["frame_id"] for row in rows], [2, 3])
        rows = self.storage.query_frames(self.run_id, start_timestamp=self.timestamp(15), end_timestamp=self.timestamp(15))
        self.assertEqual([row["frame_id"] for row in rows], [2])

    def test_frame_type_and_zone_filters(self) -> None:
        for telemetry_id, zone in ((1, "MAIN_GATE"), (2, "RESTRICTED_STORAGE")):
            self.storage.insert_telemetry(self.run_id, self.telemetry(telemetry_id, zone=zone))
        self.storage.insert_frame(self.run_id, self.frame(1, telemetry_id=1))
        self.storage.insert_frame(self.run_id, self.frame(2, telemetry_id=2))
        self.storage.insert_frame(self.run_id, self.frame(3, telemetry_id=2, detections=[self.detection("P001", "PERSON")]))
        rows = self.storage.query_frames(self.run_id, object_type="TRUCK", zone="RESTRICTED_STORAGE")
        self.assertEqual([row["frame_id"] for row in rows], [2])

    def test_missing_telemetry_remains_unknown_without_automatic_matching(self) -> None:
        self.storage.insert_telemetry(self.run_id, self.telemetry())
        self.storage.insert_frame(self.run_id, self.frame())
        result = self.storage.get_frame(self.run_id, 1)
        self.assertIsNone(result["telemetry_id"])
        self.assertEqual(result["zone"], "UNKNOWN")
        self.assertEqual(len(self.storage.query_frames(self.run_id, zone="UNKNOWN")), 1)
        self.assertEqual(self.storage.query_frames(self.run_id, zone="MAIN_GATE"), [])

    def test_latest_telemetry_never_returns_future_sample(self) -> None:
        for telemetry_id, seconds in ((1, 0), (2, 15), (3, 30)):
            self.storage.insert_telemetry(self.run_id, self.telemetry(telemetry_id, seconds))
        self.assertIsNone(self.storage.get_latest_telemetry(self.run_id, self.timestamp(-1)))
        for seconds, expected_id in ((14, 1), (15, 2), (29, 2), (1000, 3)):
            with self.subTest(seconds=seconds):
                self.assertEqual(self.storage.get_latest_telemetry(self.run_id, self.timestamp(seconds))["telemetry_id"], expected_id)
        self.assertIsNone(self.storage.get_latest_telemetry("other-run", self.timestamp(1000)))

    def test_event_insert_update_and_open_events(self) -> None:
        self.insert_manual_visit()
        self.assertEqual(len(self.storage.get_open_events(self.run_id)), 1)
        self.storage.insert_frame(self.run_id, self.frame(2, 15))
        changes = {
            "last_seen_at": self.timestamp(15), "last_frame_id": 2, "observation_count": 2,
            "exit_confirmed": True, "status": "CLOSED", "end_reason": "EXIT",
        }
        self.assertTrue(self.storage.update_event(self.run_id, 1, changes))
        event = self.storage.get_event(self.run_id, 1)
        self.assertEqual(event, {**self.event(), **changes, "run_id": self.run_id})
        self.assertIs(event["entry_confirmed"], True)
        self.assertIs(event["exit_confirmed"], True)
        self.assertEqual(self.storage.get_open_events(self.run_id), [])
        self.assertFalse(self.storage.update_event(self.run_id, 99, {"label": "Missing"}))
        self.assertIsNone(self.storage.get_event(self.run_id, 99))

    def test_multiple_visits_remain_separate_and_ordered(self) -> None:
        self.insert_manual_visit()
        self.storage.update_event(self.run_id, 1, {"status": "CLOSED", "end_reason": "EXIT"})
        self.storage.insert_frame(self.run_id, self.frame(2, 90))
        self.storage.insert_event(self.run_id, self.event(
            2, first_seen_at=self.timestamp(90), last_seen_at=self.timestamp(90),
            first_frame_id=2, last_frame_id=2,
        ))
        history = self.storage.get_object_history(self.run_id, "T001")
        self.assertEqual([event["event_id"] for event in history], [1, 2])
        self.assertEqual([event["event_id"] for event in self.storage.get_open_events(self.run_id)], [2])
        self.assertEqual(self.storage.get_object_history(self.run_id, "T00"), [])

    def test_event_authorization_round_trip(self) -> None:
        self.storage.insert_frame(self.run_id, self.frame())
        for event_id, authorized in enumerate((True, False, None), start=1):
            self.storage.insert_event(self.run_id, self.event(event_id, authorized=authorized))
            self.assertIs(self.storage.get_event(self.run_id, event_id)["authorized"], authorized)
        self.storage.update_event(self.run_id, 1, {"authorized": None})
        self.storage.update_event(self.run_id, 3, {"authorized": False})
        self.assertIsNone(self.storage.get_event(self.run_id, 1)["authorized"])
        self.assertIs(self.storage.get_event(self.run_id, 3)["authorized"], False)

    def test_event_evidence_excludes_unrelated_objects_zones_and_times(self) -> None:
        self.storage.insert_telemetry(self.run_id, self.telemetry(1, zone="MAIN_GATE"))
        self.storage.insert_telemetry(self.run_id, self.telemetry(2, zone="PARKING"))
        observations = [
            self.frame(1, 0, telemetry_id=1),
            self.frame(2, 15, telemetry_id=1, detections=[self.detection("P001", "PERSON")]),
            self.frame(3, 30, telemetry_id=2),
            self.frame(4, 45, telemetry_id=1),
            self.frame(5, 60, telemetry_id=1),
        ]
        for frame in observations:
            self.storage.insert_frame(self.run_id, frame)
        self.storage.insert_event(self.run_id, self.event(
            zone="MAIN_GATE", last_seen_at=self.timestamp(45), last_frame_id=4, observation_count=2,
        ))
        self.assertEqual([f["frame_id"] for f in self.storage.get_event_evidence(self.run_id, 1)], [1, 4])
        self.assertEqual(self.storage.get_event_evidence(self.run_id, 99), [])

    def test_event_evidence_with_unknown_zone_and_timestamp_ties(self) -> None:
        for frame_id in (1, 2, 3):
            self.storage.insert_frame(self.run_id, self.frame(frame_id))
        self.storage.insert_event(self.run_id, self.event(first_frame_id=2, last_frame_id=2))
        self.assertEqual([f["frame_id"] for f in self.storage.get_event_evidence(self.run_id, 1)], [2])

    def test_alert_insertion_deduplicates_event_rule_only(self) -> None:
        self.insert_manual_visit()
        original = self.alert()
        self.assertTrue(self.storage.insert_alert(self.run_id, original))
        self.assertFalse(self.storage.insert_alert(self.run_id, self.alert(2, message="Duplicate")))
        self.assertEqual(self.storage.get_alerts(self.run_id), [{**original, "run_id": self.run_id}])
        self.assertTrue(self.storage.insert_alert(self.run_id, self.alert(
            2, rule_id="UNAUTHORIZED_RESTRICTED_AFTER_HOURS",
        )))
        self.assertEqual(len(self.storage.get_alerts(self.run_id)), 2)

    def test_alert_insertion_does_not_hide_other_integrity_errors(self) -> None:
        self.insert_manual_visit()
        self.storage.insert_alert(self.run_id, self.alert())
        invalid_alerts = [
            self.alert(rule_id="UNAUTHORIZED_RESTRICTED_AFTER_HOURS"),  # Duplicate primary key.
            self.alert(2, event_id=999),
            self.alert(2, trigger_frame_id=999),  # Duplicate rule must not hide a bad FK.
            self.alert(2, rule_id="UNAUTHORIZED_RESTRICTED_AFTER_HOURS", trigger_frame_id=999),
            self.alert(2, severity="CRITICAL"),
            self.alert(2, rule_id="NOT_A_RULE"),
        ]
        for alert in invalid_alerts:
            with self.subTest(alert=alert), self.assertRaises(sqlite3.IntegrityError):
                self.storage.insert_alert(self.run_id, alert)
        self.assertEqual(len(self.storage.get_alerts(self.run_id)), 1)
        self.storage.insert_alert(self.run_id, self.alert(2, rule_id="UNAUTHORIZED_RESTRICTED_AFTER_HOURS"))
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.insert_alert(self.run_id, self.alert(2))
        self.assertEqual(len(self.storage.get_alerts(self.run_id)), 2)

    def test_session_statistics_are_calculated_from_records(self) -> None:
        self.storage.insert_telemetry(self.run_id, self.telemetry(1))
        self.storage.insert_telemetry(self.run_id, self.telemetry(2, 15))
        self.storage.insert_frame(self.run_id, self.frame(1, telemetry_id=1))
        self.storage.insert_frame(self.run_id, self.frame(
            2, 15, telemetry_id=2, detections=[self.detection(), self.detection("P001", "PERSON")],
        ))
        self.storage.insert_frame(self.run_id, self.frame(3, 30, telemetry_id=2, detections=[]))
        self.storage.insert_frame(self.run_id, self.frame(4, 45))
        self.storage.insert_event(self.run_id, self.event(zone="MAIN_GATE"))
        self.storage.insert_event(self.run_id, self.event(
            2, first_frame_id=4, last_frame_id=4,
            first_seen_at=self.timestamp(45), last_seen_at=self.timestamp(45),
        ))
        self.storage.insert_event(self.run_id, self.event(
            3, object_id="P001", object_type="PERSON", zone="MAIN_GATE", entry_confirmed=False,
            first_frame_id=2, last_frame_id=2,
            first_seen_at=self.timestamp(15), last_seen_at=self.timestamp(15),
        ))
        self.storage.insert_alert(self.run_id, self.alert())
        self.assertEqual(self.storage.get_session_statistics(self.run_id), {
            "frame_count": 4, "telemetry_count": 2, "raw_detection_count": 4,
            "event_count": 3, "unique_object_count": 2, "alert_count": 1,
            "unmatched_telemetry_frame_count": 1,
            "confirmed_entries_by_object": {"P001": 0, "T001": 2},
        })
        empty = self.storage.get_session_statistics("empty-run")
        self.assertEqual(empty.pop("confirmed_entries_by_object"), {})
        self.assertTrue(all(value == 0 for value in empty.values()))

    def test_identical_ids_are_isolated_between_runs(self) -> None:
        for run_id, zone, authorized in (("run-a", "MAIN_GATE", True), ("run-b", "PARKING", False)):
            self.storage.insert_telemetry(run_id, self.telemetry(zone=zone))
            self.storage.insert_frame(run_id, self.frame(telemetry_id=1, description=run_id))
            self.storage.insert_event(run_id, self.event(zone=zone, label=run_id, authorized=authorized))
            self.assertTrue(self.storage.insert_alert(run_id, self.alert(message=run_id)))
        for run_id, zone in (("run-a", "MAIN_GATE"), ("run-b", "PARKING")):
            with self.subTest(run_id=run_id):
                self.assertEqual(self.storage.get_telemetry(run_id, 1)["zone"], zone)
                self.assertEqual(self.storage.get_latest_telemetry(run_id, self.timestamp())["zone"], zone)
                self.assertEqual(self.storage.get_frame(run_id, 1)["description"], run_id)
                self.assertEqual(self.storage.get_event(run_id, 1)["label"], run_id)
                self.assertEqual([f["zone"] for f in self.storage.query_frames(run_id)], [zone])
                self.assertEqual([e["zone"] for e in self.storage.query_events(run_id)], [zone])
                self.assertEqual([e["zone"] for e in self.storage.get_open_events(run_id)], [zone])
                self.assertEqual([e["zone"] for e in self.storage.get_object_history(run_id, "T001")], [zone])
                self.assertEqual([f["zone"] for f in self.storage.get_event_evidence(run_id, 1)], [zone])
                self.assertEqual([a["message"] for a in self.storage.get_alerts(run_id, object_id="T001")], [run_id])
                stats = self.storage.get_session_statistics(run_id)
                self.assertEqual((stats["frame_count"], stats["telemetry_count"], stats["event_count"], stats["alert_count"]), (1, 1, 1, 1))
        self.storage.update_event("run-a", 1, {"label": "Updated"})
        self.assertEqual(self.storage.get_event("run-b", 1)["label"], "run-b")

    def test_failed_write_rolls_back_entire_transaction(self) -> None:
        self.storage.insert_telemetry("existing-run", self.telemetry())
        with self.assertRaises(sqlite3.IntegrityError):
            with self.storage.transaction():
                self.storage.insert_telemetry(self.run_id, self.telemetry())
                self.storage.insert_frame(self.run_id, self.frame(telemetry_id=1))
                self.storage.insert_event(self.run_id, self.event())
                self.storage.insert_alert(self.run_id, self.alert())
                self.storage.insert_frame(self.run_id, self.frame(telemetry_id=1))
        self.assertIsNone(self.storage.get_telemetry(self.run_id, 1))
        self.assertEqual(self.storage.query_frames(self.run_id), [])
        self.assertEqual(self.storage.query_events(self.run_id), [])
        self.assertEqual(self.storage.get_alerts(self.run_id), [])
        self.assertIsNotNone(self.storage.get_telemetry("existing-run", 1))
        with self.storage.transaction():
            self.storage.insert_frame(self.run_id, self.frame())
        self.assertIsNotNone(self.storage.get_frame(self.run_id, 1))

    def test_duplicate_frame_is_rejected_without_overwrite(self) -> None:
        self.storage.insert_frame(self.run_id, self.frame(description="Original"))
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.insert_frame(self.run_id, self.frame(description="Replacement"))
        self.assertEqual(self.storage.get_frame(self.run_id, 1)["description"], "Original")

    def test_explicit_commit_and_file_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "storage-test.sqlite"
            writer = Storage(path)
            try:
                writer.insert_telemetry(self.run_id, self.telemetry())
                with writer.transaction():
                    writer.insert_frame(self.run_id, self.frame(telemetry_id=1))
                    writer.insert_event(self.run_id, self.event(zone="MAIN_GATE"))
            finally:
                writer.close()
            reader = Storage(path)
            try:
                self.assertEqual(reader.get_frame(self.run_id, 1)["zone"], "MAIN_GATE")
                self.assertEqual(len(reader.get_object_history(self.run_id, "T001")), 1)
            finally:
                reader.close()

    def test_nested_transactions_are_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            with self.storage.transaction():
                self.storage.insert_frame(self.run_id, self.frame())
                with self.storage.transaction():
                    pass
        self.assertIsNone(self.storage.get_frame(self.run_id, 1))

    def test_pagination_does_not_limit_statistics_or_full_history(self) -> None:
        with self.storage.transaction():
            for record_id in range(1, 106):
                timestamp = self.timestamp(record_id)
                self.storage.insert_frame(self.run_id, self.frame(record_id, record_id))
                self.storage.insert_event(self.run_id, self.event(
                    record_id, first_frame_id=record_id, last_frame_id=record_id,
                    first_seen_at=timestamp, last_seen_at=timestamp,
                ))
                self.storage.insert_alert(self.run_id, self.alert(
                    record_id, event_id=record_id, trigger_frame_id=record_id,
                    timestamp=timestamp, evidence_frame_ids=[record_id],
                ))
        for query, id_field in (
            (self.storage.query_frames, "frame_id"),
            (self.storage.query_events, "event_id"),
            (self.storage.get_alerts, "alert_id"),
        ):
            self.assertEqual(len(query(self.run_id)), 100)
            self.assertEqual([r[id_field] for r in query(self.run_id, limit=2, offset=100)], [101, 102])
            self.assertEqual(query(self.run_id, limit=0), [])
            self.assertEqual(len(query(self.run_id, limit=None)), 105)
        self.assertEqual(len(self.storage.get_object_history(self.run_id, "T001")), 105)
        self.assertEqual(len(self.storage.get_open_events(self.run_id)), 105)
        self.storage.update_event(self.run_id, 1, {
            "last_frame_id": 105, "last_seen_at": self.timestamp(105), "observation_count": 105,
        })
        self.assertEqual(len(self.storage.get_event_evidence(self.run_id, 1)), 105)
        stats = self.storage.get_session_statistics(self.run_id)
        for field in ("frame_count", "raw_detection_count", "event_count", "alert_count", "unmatched_telemetry_frame_count"):
            self.assertEqual(stats[field], 105)
        self.assertEqual(stats["confirmed_entries_by_object"], {"T001": 105})

    def test_event_query_filters(self) -> None:
        self.storage.insert_frame(self.run_id, self.frame())
        self.storage.insert_frame(self.run_id, self.frame(2, 15))
        self.storage.insert_event(self.run_id, self.event())
        self.storage.insert_event(self.run_id, self.event(
            2, object_id="P001", object_type="PERSON", zone="GARAGE", status="CLOSED",
            end_reason="SESSION_END", first_frame_id=2, last_frame_id=2,
            first_seen_at=self.timestamp(15), last_seen_at=self.timestamp(15),
        ))
        rows = self.storage.query_events(
            self.run_id, object_id="P001", object_type="PERSON", zone="GARAGE", status="CLOSED",
            start_timestamp=self.timestamp(15), end_timestamp=self.timestamp(15),
        )
        self.assertEqual([row["event_id"] for row in rows], [2])
        for filters in (
            {"object_id": "P001", "object_type": "TRUCK"}, {"zone": "MAIN_GATE"},
            {"object_id": "P001", "status": "OPEN"}, {"start_timestamp": self.timestamp(16)},
            {"end_timestamp": self.timestamp(-1)},
        ):
            with self.subTest(filters=filters):
                self.assertEqual(self.storage.query_events(self.run_id, **filters), [])

    def test_alert_query_filters_and_order(self) -> None:
        self.insert_manual_visit()
        self.storage.insert_frame(self.run_id, self.frame(2, 15, detections=[self.detection("P001", "PERSON")]))
        self.storage.insert_event(self.run_id, self.event(
            2, object_id="P001", object_type="PERSON", first_frame_id=2, last_frame_id=2,
            first_seen_at=self.timestamp(15), last_seen_at=self.timestamp(15),
        ))
        self.storage.insert_alert(self.run_id, self.alert(
            2, event_id=2, timestamp=self.timestamp(15), trigger_frame_id=2, evidence_frame_ids=[2],
        ))
        self.storage.insert_alert(self.run_id, self.alert(severity="LOW"))
        self.assertEqual([a["alert_id"] for a in self.storage.get_alerts(self.run_id)], [1, 2])
        rows = self.storage.get_alerts(
            self.run_id, event_id=2, object_id="P001", rule_id="AFTER_HOURS_LOITERING",
            severity="HIGH", start_timestamp=self.timestamp(15), end_timestamp=self.timestamp(15),
        )
        self.assertEqual([row["alert_id"] for row in rows], [2])
        self.assertEqual(rows[0]["evidence_frame_ids"], [2])
        for filters in (
            {"event_id": 99}, {"object_id": "P00"}, {"severity": "MEDIUM"},
            {"rule_id": "UNAUTHORIZED_RESTRICTED_AFTER_HOURS"},
            {"start_timestamp": self.timestamp(16)}, {"end_timestamp": self.timestamp(-1)},
        ):
            with self.subTest(filters=filters):
                self.assertEqual(self.storage.get_alerts(self.run_id, **filters), [])

    def test_check_constraints_reject_invalid_records(self) -> None:
        self.storage.insert_frame(self.run_id, self.frame())
        for changes in (
            {"zone": "INVALID"}, {"object_type": "DRONE"}, {"authorized": 2},
            {"entry_confirmed": -1}, {"exit_confirmed": 2}, {"observation_count": 0},
            {"status": "INVALID"}, {"end_reason": "EXIT"},
            {"status": "CLOSED", "end_reason": None},
            {"status": "CLOSED", "end_reason": "INVALID"},
            {"last_seen_at": self.timestamp(-1)},
        ):
            with self.subTest(changes=changes), self.assertRaises(sqlite3.IntegrityError):
                self.storage.insert_event(self.run_id, self.event(**changes))
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.insert_frame(self.run_id, self.frame(2, source="INVALID"))
        for changes in ({"zone": "INVALID"}, {"battery_pct": 101}, {"heading_deg": 360}):
            with self.subTest(changes=changes), self.assertRaises(sqlite3.IntegrityError):
                self.storage.insert_telemetry(self.run_id, self.telemetry(**changes))

    def test_timestamp_format_is_enforced(self) -> None:
        for value in (
            "2026-12-24T06:30:00Z", "2026-12-24T06:30:00.000+00:00",
            "2026-02-30T06:30:00.000Z", "not-a-timestamp",
        ):
            with self.subTest(timestamp=value), self.assertRaises(ValueError):
                self.storage.insert_frame(self.run_id, self.frame(timestamp=value))
        with self.assertRaises(ValueError):
            self.storage.query_frames(self.run_id, start_timestamp=self.timestamp(15), end_timestamp=self.timestamp())
        self.assertEqual(self.storage.query_frames(self.run_id), [])

    def test_invalid_updates_and_pagination_are_rejected(self) -> None:
        self.insert_manual_visit()
        for changes in ({}, {"run_id": "other-run"}, {"event_id": 2}, {"label = NULL --": "x"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.storage.update_event(self.run_id, 1, changes)
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.update_event(self.run_id, 1, {"authorized": 2})
        self.assertIsNone(self.storage.get_event(self.run_id, 1)["authorized"])
        for options in ({"limit": -1}, {"offset": -1}, {"limit": True}, {"limit": "10"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.storage.query_frames(self.run_id, **options)


class DeterministicEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = Storage()
        self.addCleanup(self.storage.close)
        self.fixture = load_scenarios()
        self.config = self.fixture["config"]
        self.run_id = "engine-test"

    @staticmethod
    def timestamp(seconds: float = 0) -> str:
        # December 24, 00:01 local time is December 23 in UTC.
        start = datetime(2026, 12, 23, 18, 31, tzinfo=timezone.utc)
        return (start + timedelta(seconds=seconds)).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def frame(
        self, frame_id=1, seconds=0, *, object_id="P001", object_type="PERSON",
        action="PRESENT", authorized=None, detections=None,
    ) -> dict:
        return {
            "frame_id": frame_id, "timestamp": self.timestamp(seconds), "source": "CUSTOM",
            "description": "Reviewer-supplied simulated observation",
            "detections": [{
                "object_id": object_id, "object_type": object_type, "label": "Simulated object",
                "action": action, "authorized": authorized,
            }] if detections is None else detections,
        }

    def telemetry(self, telemetry_id=1, seconds=0, zone="MAIN_GATE") -> dict:
        return {
            **self.fixture["scenarios"][0]["telemetry"][0], "telemetry_id": telemetry_id,
            "timestamp": self.timestamp(seconds), "zone": zone,
        }

    def submit(self, frame_id, seconds, *, zone="MAIN_GATE", run_id=None, **detection) -> dict:
        run_id = self.run_id if run_id is None else run_id
        ingest_telemetry(self.storage, run_id, self.telemetry(frame_id, seconds, zone))
        return process_frame(self.storage, run_id, self.frame(frame_id, seconds, **detection), self.config)

    def test_all_presets_match_ground_truth_without_consuming_it(self) -> None:
        for scenario in self.fixture["scenarios"]:
            with self.subTest(scenario=scenario["scenario_id"]):
                raw = deepcopy(scenario)
                # Deliberately wrong ground truth must have no effect on production decisions.
                raw["expected"] = {"alert_count": 999, "events": "DO NOT USE"}
                raw["frames"].reverse()
                raw["telemetry"].reverse()
                before = deepcopy(raw)
                run_id = scenario["scenario_id"]
                result = run_scenario(self.storage, run_id, raw, self.config)
                self.assertEqual(raw, before)
                expected = scenario["expected"]
                for field in (
                    "frame_count", "raw_detection_count", "event_count", "alert_count",
                    "telemetry_warning_count", "confirmed_entries_by_object",
                ):
                    self.assertEqual(result["statistics"][field], expected[field], field)
                self.assertEqual(result["statistics"]["telemetry_count"], len(scenario["telemetry"]))
                self.assertEqual([w["frame_id"] for w in result["warnings"]], expected["unmatched_telemetry_frame_ids"])
                actual_alerts = []
                for alert in result["alerts"]:
                    event = self.storage.get_event(run_id, alert["event_id"])
                    actual_alerts.append({
                        "rule_id": alert["rule_id"], "object_id": event["object_id"], "zone": event["zone"],
                        "severity": alert["severity"], "trigger_frame_id": alert["trigger_frame_id"],
                        "trigger_timestamp": alert["timestamp"], "evidence_frame_ids": alert["evidence_frame_ids"],
                    })
                self.assertEqual(actual_alerts, expected["alerts"])
                for check in expected["frame_search_checks"]:
                    frames = self.storage.query_frames(run_id, object_id=check["object_id"])
                    self.assertEqual([f["frame_id"] for f in frames], check["expected_frame_ids"])
                if run_id == "industrial_perimeter_breach":
                    self.assertEqual(result["warnings"][0]["code"], "STALE_TELEMETRY")
                    self.assertEqual(result["warnings"][0]["telemetry_age_seconds"], 15)
                    self.assertEqual(result["frame_results"][-1]["zone"], "UNKNOWN")
                    self.assertIsNone(self.storage.get_frame(run_id, 6)["telemetry_id"])
                    self.assertEqual([e["object_id"] for e in self.storage.get_open_events(run_id)], ["T005"])
                elif run_id == "midnight_loitering_repeat_vehicle":
                    self.assertEqual([len(r["alerts"]) for r in result["frame_results"]], [0, 0, 0, 0, 1, 0, 0])

    def test_invalid_frames_are_rejected_without_mutation_or_writes(self) -> None:
        bad_frames = []
        for changes in (
            {"frame_id": True}, {"frame_id": 0}, {"frame_id": -1}, {"frame_id": "1"},
            {"timestamp": "2026-12-24T00:00:00Z"}, {"timestamp": "2026-02-30T00:00:00.000Z"},
            {"description": "  "}, {"source": "CAMERA"}, {"detections": {}},
            {"telemetry_id": None}, {"zone": "MAIN_GATE"},
        ):
            bad_frames.append({**self.frame(), **changes})
        missing = self.frame()
        del missing["description"]
        bad_frames.append(missing)
        for changes in (
            {"object_id": " "}, {"label": ""}, {"object_type": "DRONE"}, {"action": "WAIT"},
            {"authorized": 0}, {"authorized": 1}, {"authorized": "false"},
        ):
            frame = self.frame()
            frame["detections"][0].update(changes)
            bad_frames.append(frame)
        repeated = self.frame()
        repeated["detections"] *= 2
        bad_frames.append(repeated)
        for frame in bad_frames:
            with self.subTest(frame=frame):
                before = deepcopy(frame)
                with self.assertRaises(ValueError):
                    process_frame(self.storage, self.run_id, frame, self.config)
                self.assertEqual(frame, before)
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["frame_count"], 0)

    def test_invalid_telemetry_and_duplicate_ids_are_rejected(self) -> None:
        for changes in (
            {"telemetry_id": True}, {"telemetry_id": 0}, {"timestamp": "bad"},
            {"latitude": 91}, {"longitude": -181}, {"altitude_m": -1},
            {"battery_pct": 101}, {"heading_deg": 360}, {"latitude": float("nan")},
            {"altitude_m": float("inf")}, {"battery_pct": True}, {"zone": "INVALID"},
            {"altitude_m": 10**400},
        ):
            telemetry = {**self.telemetry(), **changes}
            before = repr(telemetry)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ingest_telemetry(self.storage, self.run_id, telemetry)
            self.assertEqual(repr(telemetry), before)
        ingest_telemetry(self.storage, self.run_id, self.telemetry())
        with self.assertRaisesRegex(ValueError, "duplicate telemetry_id"):
            ingest_telemetry(self.storage, self.run_id, self.telemetry())
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["telemetry_count"], 1)

    def test_valid_inputs_allow_empty_detections_and_exact_authorization_values(self) -> None:
        frame = self.frame(detections=[])
        before = deepcopy(frame)
        validate_frame(frame)
        validate_telemetry(self.telemetry())
        self.assertEqual(frame, before)
        for authorized in (True, False, None):
            validate_frame(self.frame(authorized=authorized))
        result = self.submit(1, 0, detections=[])
        self.assertEqual(result["frame"]["source"], "CUSTOM")
        self.assertEqual(result["events"], [])
        self.assertEqual(result["alerts"], [])

    def test_fusion_missing_future_and_inclusive_tolerance_boundary(self) -> None:
        ingest_telemetry(self.storage, self.run_id, self.telemetry(1, 0))
        ingest_telemetry(self.storage, self.run_id, self.telemetry(2, 10))
        for seconds, status, age in ((-1, "MISSING", None), (2, "MATCHED", 2), (2.001, "STALE", 2.001)):
            with self.subTest(seconds=seconds):
                result = fuse_frame(self.storage, self.run_id, self.frame(1, seconds), self.config)
                self.assertEqual(result["fusion_status"], status)
                self.assertEqual(result["telemetry_age_seconds"], age)
                if status == "MATCHED":
                    self.assertEqual(result["matched_telemetry"]["telemetry_id"], 1)
                    self.assertEqual(result["warnings"], [])
                else:
                    self.assertIsNone(result["matched_telemetry"])
                    self.assertEqual(result["zone"], "UNKNOWN")
                    self.assertEqual(len(result["warnings"]), 1)
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["frame_count"], 0)

    def test_custom_frame_with_missing_telemetry_is_stored_without_location_alert(self) -> None:
        frame = self.frame(object_id="CUSTOM-TRUCK", object_type="TRUCK", action="ENTER", authorized=False)
        result = process_frame(self.storage, self.run_id, frame, self.config)
        self.assertEqual(result["fusion_status"], "MISSING")
        self.assertEqual(result["warnings"][0]["code"], "MISSING_TELEMETRY")
        self.assertIsNone(result["frame"]["telemetry_id"])
        self.assertEqual(result["events"][0]["zone"], "UNKNOWN")
        self.assertEqual(result["alerts"], [])

    def test_repeat_visits_and_exit_only_observations_preserve_entry_truth(self) -> None:
        for frame_id, action in enumerate(("ENTER", "ENTER", "EXIT", "PRESENT", "EXIT", "EXIT"), start=1):
            self.submit(frame_id, (frame_id - 1) * 15, action=action)
        history = self.storage.get_object_history(self.run_id, "P001")
        self.assertEqual([e["observation_count"] for e in history], [3, 2, 1])
        self.assertEqual([e["entry_confirmed"] for e in history], [True, False, False])
        self.assertTrue(all(e["exit_confirmed"] and e["end_reason"] == "EXIT" for e in history))
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["confirmed_entries_by_object"], {"P001": 1})

    def test_gap_boundary_and_missing_observations_do_not_fabricate_exit(self) -> None:
        self.submit(1, 0, action="ENTER")
        self.submit(2, 20)
        self.submit(3, 40, detections=[])
        self.assertEqual(len(self.storage.get_open_events(self.run_id)), 1)
        result = self.submit(4, 41)
        old, new = self.storage.get_object_history(self.run_id, "P001")
        self.assertEqual(old["end_reason"], "OBSERVATION_GAP")
        self.assertEqual(old["last_seen_at"], self.timestamp(20))
        self.assertEqual(old["observation_count"], 2)
        self.assertFalse(old["exit_confirmed"])
        self.assertFalse(new["entry_confirmed"])
        self.assertEqual(len(result["events"]), 2)
        for frame_id, seconds in ((5, 56), (6, 71), (7, 86)):
            self.submit(frame_id, seconds)
        self.assertEqual(self.storage.get_alerts(self.run_id), [])
        self.submit(8, 107, detections=[])
        self.assertEqual(self.storage.get_open_events(self.run_id), [])
        self.assertFalse(self.storage.get_event(self.run_id, new["event_id"])["exit_confirmed"])

    def test_zone_changes_restart_observed_duration(self) -> None:
        for changed_zone in ("PARKING", "UNKNOWN"):
            run_id = changed_zone
            for frame_id, seconds in enumerate((0, 15, 30, 45), start=1):
                self.submit(frame_id, seconds, run_id=run_id)
            self.submit(5, 60, zone=changed_zone, run_id=run_id)
            self.assertEqual(self.storage.get_event(run_id, 1)["end_reason"], "ZONE_CHANGE")
            self.assertEqual(self.storage.get_event(run_id, 1)["last_seen_at"], self.timestamp(45))
            self.assertEqual(self.storage.get_alerts(run_id), [])
            for frame_id, seconds in enumerate((75, 90, 105, 120, 135), start=6):
                result = self.submit(frame_id, seconds, run_id=run_id)
            self.assertEqual(result["alerts"][0]["evidence_frame_ids"], [6, 7, 8, 9, 10])

    def test_loitering_threshold_actions_and_deduplication(self) -> None:
        for action in ("ENTER", "PRESENT", "EXIT"):
            for frame_id, seconds in enumerate((0, 15, 30, 45, 59), start=1):
                result = self.submit(frame_id, seconds, run_id=action)
                self.assertEqual(result["alerts"], [])
            result = self.submit(6, 60, action=action, run_id=action)
            self.assertEqual(len(result["alerts"]), 0 if action == "EXIT" else 1)
            if result["alerts"]:
                self.assertIn("60 seconds", result["alerts"][0]["reason"])
                self.assertEqual(result["alerts"][0]["evidence_frame_ids"], [1, 2, 3, 4, 5, 6])
            later = self.submit(7, 75, run_id=action)
            self.assertEqual(later["alerts"], [])

    def test_breach_requires_explicit_current_authorization_vehicle_zone_and_action(self) -> None:
        cases = [
            ("TRUCK", False, "RESTRICTED_GATE", "ENTER", True),
            ("CAR", False, "RESTRICTED_STORAGE", "PRESENT", True),
            ("MOTORCYCLE", False, "RESTRICTED_STORAGE", "PRESENT", True),
            ("TRUCK", True, "RESTRICTED_GATE", "ENTER", False),
            ("TRUCK", None, "RESTRICTED_GATE", "ENTER", False),
            ("PERSON", False, "RESTRICTED_GATE", "ENTER", False),
            ("OTHER", False, "RESTRICTED_GATE", "ENTER", False),
            ("TRUCK", False, "MAIN_GATE", "ENTER", False),
            ("TRUCK", False, "UNKNOWN", "ENTER", False),
            ("TRUCK", False, "RESTRICTED_GATE", "EXIT", False),
        ]
        for index, (object_type, authorized, zone, action, should_alert) in enumerate(cases):
            with self.subTest(case=index):
                result = self.submit(
                    1, 0, run_id=str(index), object_type=object_type, authorized=authorized,
                    zone=zone, action=action,
                )
                self.assertEqual(bool(result["alerts"]), should_alert)
        self.submit(1, 0, object_type="TRUCK", authorized=True, zone="RESTRICTED_GATE")
        result = self.submit(2, 15, object_type="TRUCK", authorized=False, zone="RESTRICTED_GATE")
        self.assertEqual(result["alerts"][0]["evidence_frame_ids"], [2])
        result = self.submit(3, 30, object_type="TRUCK", authorized=None, zone="RESTRICTED_GATE")
        self.assertEqual(result["alerts"], [])
        self.assertIsNone(result["events"][0]["authorized"])

    def test_after_hours_boundaries_and_documented_timezone_fallback(self) -> None:
        for local_time, should_alert in (
            ("21:59:59", False), ("22:00:00", True), ("23:59:59", True),
            ("00:00:00", True), ("05:59:59", True), ("06:00:00", False),
        ):
            local = datetime.fromisoformat("2026-12-24T" + local_time + "+05:30")
            timestamp = local.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            telemetry = {**self.telemetry(zone="RESTRICTED_GATE"), "timestamp": timestamp}
            frame = {**self.frame(object_type="TRUCK", authorized=False), "timestamp": timestamp}
            ingest_telemetry(self.storage, local_time, telemetry)
            with self.subTest(time=local_time), patch("engine.ZoneInfo", side_effect=ZoneInfoNotFoundError):
                result = process_frame(self.storage, local_time, frame, self.config)
                self.assertEqual(bool(result["alerts"]), should_alert)

    def test_duplicate_and_out_of_order_frames_leave_context_unchanged(self) -> None:
        self.submit(10, 30)
        before = self.storage.get_session_statistics(self.run_id)
        for frame in (self.frame(10, 45), self.frame(11, 29), self.frame(9, 45), self.frame(11, 30)):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                process_frame(self.storage, self.run_id, frame, self.config)
        self.assertEqual(self.storage.get_session_statistics(self.run_id), before)
        self.assertEqual(self.storage.get_event(self.run_id, 1)["observation_count"], 1)

    def test_failure_rolls_back_frame_closures_events_and_alerts(self) -> None:
        self.submit(1, 0, object_type="TRUCK", action="ENTER", authorized=False)
        original_event = self.storage.get_event(self.run_id, 1)
        ingest_telemetry(self.storage, self.run_id, self.telemetry(2, 15, "RESTRICTED_GATE"))
        frame = self.frame(2, 15, object_type="TRUCK", authorized=False)
        real_insert = self.storage.insert_alert

        def fail_after_insert(run_id, alert):
            real_insert(run_id, alert)
            raise RuntimeError("Simulated failure after alert insertion")

        with patch.object(self.storage, "insert_alert", side_effect=fail_after_insert):
            with self.assertRaisesRegex(RuntimeError, "Simulated failure"):
                process_frame(self.storage, self.run_id, frame, self.config)
        self.assertIsNone(self.storage.get_frame(self.run_id, 2))
        self.assertIsNone(self.storage.get_event(self.run_id, 2))
        self.assertEqual(self.storage.get_event(self.run_id, 1), original_event)
        self.assertEqual(self.storage.get_alerts(self.run_id), [])
        retry = process_frame(self.storage, self.run_id, frame, self.config)
        self.assertEqual(retry["alerts"][0]["event_id"], 2)
        self.assertEqual(retry["alerts"][0]["alert_id"], 1)

    def test_alert_evidence_must_exist_in_current_run(self) -> None:
        for frame_id, seconds in enumerate((0, 15, 30, 45), start=1):
            self.submit(frame_id, seconds)
        self.storage.insert_frame("other-run", self.frame(99, 60))
        wrong_evidence = self.storage.query_frames(self.run_id) + [self.storage.get_frame("other-run", 99)]
        ingest_telemetry(self.storage, self.run_id, self.telemetry(5, 60))
        with patch.object(self.storage, "get_event_evidence", return_value=wrong_evidence):
            with self.assertRaisesRegex(ValueError, "Alert evidence"):
                process_frame(self.storage, self.run_id, self.frame(5, 60), self.config)
        self.assertIsNone(self.storage.get_frame(self.run_id, 5))
        self.assertEqual(self.storage.get_event(self.run_id, 1)["observation_count"], 4)
        self.assertEqual(len(process_frame(self.storage, self.run_id, self.frame(5, 60), self.config)["alerts"]), 1)

    def test_scenario_keeps_visits_open_for_custom_injection_and_explicit_end(self) -> None:
        scenario = self.fixture["scenarios"][2]
        run_scenario(self.storage, self.run_id, scenario, self.config)
        event = self.storage.get_open_events(self.run_id)[0]
        last_seen = datetime.fromisoformat(event["last_seen_at"].replace("Z", "+00:00"))
        later = last_seen + timedelta(seconds=15)
        timestamp = later.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        frame = {**self.frame(7, object_id="T005", object_type="TRUCK", authorized=False), "timestamp": timestamp}
        # No new telemetry: UNKNOWN remains UNKNOWN, so this is the same observed visit.
        result = process_frame(self.storage, self.run_id, frame, self.config)
        self.assertEqual(result["events"][0]["event_id"], event["event_id"])
        self.assertEqual(result["events"][0]["observation_count"], 2)
        closed = end_session(self.storage, self.run_id)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["end_reason"], "SESSION_END")
        self.assertFalse(closed[0]["exit_confirmed"])
        self.assertEqual(closed[0]["last_seen_at"], timestamp)
        self.assertEqual(self.storage.get_open_events(self.run_id), [])


class MockToolCallingModel:
    """Offline adapter: real message/tool protocol, no provider requests."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.tools = []

    def bind_tools(self, tools, **options):
        self.tools = tools
        self.options = options
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.handler(messages, len(self.calls))


class AgentTests(unittest.TestCase):
    def test_descriptive_question_retrieves_frames_before_model(self):
        frame = {"frame_id": 1, "timestamp": "2026-12-24T06:30:00.000Z", "source": "CUSTOM",
                 "description": "A person in a blue jacket waits near the gate.", "detections": []}
        self.storage.insert_frame(self.run_id, frame)
        def handler(messages, call):
            results = self.tool_results(messages)
            self.assertIn("blue jacket", results["observation-prefetch"]["records"][0]["description"])
            return self.answer("Observation in frame 1.", [{"source": "observation-prefetch",
                "path": ["records", 0, "frame_id"], "value": 1}], frames=[1])
        model = MockToolCallingModel(handler)
        result = self.ask("tell me about blue jacket person", model=model)
        self.assertEqual(result["agent_mode"], "LLM")
        self.assertIsNone(result["fallback_reason"])
        self.assertIn("blue jacket", result["response"])
        self.assertEqual([t["tool"] for t in result["trace"] if "tool" in t], ["query_frames"])

    def setUp(self):
        self.storage = Storage()
        self.addCleanup(self.storage.close)
        self.fixture = load_scenarios()
        self.config = self.fixture["config"]
        self.run_id = "agent-test"

    def seed(self, index=1, run_id=None):
        return run_scenario(self.storage, run_id or self.run_id,
                            self.fixture["scenarios"][index], self.config)

    def ask(self, question, **kwargs):
        return run_agent(self.storage, self.run_id, "QUESTION", question=question,
                         api_key="", **kwargs)

    @staticmethod
    def tool_reply(name, args, call_id):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])

    @staticmethod
    def tool_results(messages):
        return {m.tool_call_id: json.loads(m.content) for m in messages if isinstance(m, ToolMessage)}

    @staticmethod
    def answer(response, facts, frames=None, events=None, alerts=None):
        return AIMessage(content=json.dumps({"response": response, "facts": facts,
            "evidence": {"frame_ids": frames or [], "event_ids": events or [], "alert_ids": alerts or []}}))

    def triage_model(self):
        def handler(messages, call):
            if call == 1:
                return self.tool_reply("get_alerts", {}, "alerts")
            results = self.tool_results(messages)
            alert = results["alerts"]["records"][0]
            if call == 2:
                return AIMessage(content="", tool_calls=[
                    {"name": "query_events", "args": {"object_id": alert["object_id"]}, "id": "events"},
                    {"name": "get_event_evidence", "args": {"event_id": alert["event_id"]}, "id": "evidence"}])
            return self.answer("Verified incident for " + alert["object_id"] + ".",
                [{"source": "alerts", "path": ["records", 0, field], "value": alert[field]}
                 for field in ("object_id", "rule_id", "duration_at_trigger_seconds")],
                frames=alert["evidence_frame_ids"], events=[alert["event_id"]], alerts=[alert["alert_id"]])
        return MockToolCallingModel(handler)

    def test_actual_graph_compiles_and_invokes(self):
        graph = build_agent_graph(self.storage, self.run_id, api_key="")
        self.assertIsInstance(graph, CompiledStateGraph)
        self.assertTrue({"route_task", "process_observation", "plan_action", "execute_tools",
                         "validate_and_respond"} <= set(graph.nodes))
        result = graph.invoke({"run_id": self.run_id, "task": "SUMMARY"})
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertIn("0 frames", result["response"])

    def test_no_key_multi_turn_questions_and_trigger_evidence(self):
        self.seed()
        first = self.ask("How many times did the truck enter?")
        self.assertIn("T001 entered twice", first["response"])
        second = self.ask("Was that truck involved in any alert?", history=first["history"])
        self.assertIn("No alert was associated with T001", second["response"])
        third = self.ask("Why was the loitering alert generated?", history=second["history"])
        self.assertIn("P002", third["response"])
        self.assertIn("60 seconds", third["response"])
        self.assertEqual(third["evidence"]["frame_ids"], [1, 2, 3, 4, 5])
        self.assertEqual(third["grounding_status"], "VERIFIED")
        self.assertEqual(third["agent_mode"], "DETERMINISTIC")
        self.assertIsNotNone(third["fallback_reason"])

    def test_native_tool_calls_return_actual_results_to_mock_model(self):
        self.seed()
        def handler(messages, call):
            if call == 1:
                return self.tool_reply("query_events", {"object_type": "TRUCK"}, "events")
            results = self.tool_results(messages)
            self.assertEqual(len(results["events"]["records"]), 2)
            if call == 2:
                return self.tool_reply("get_session_statistics", {}, "stats")
            count = results["stats"]["statistics"]["confirmed_entries_by_object"]["T001"]
            return self.answer(f"T001 entered {count} times.", [
                {"source": "events", "path": ["records", 0, "object_id"], "value": "T001"},
                {"source": "stats", "path": ["statistics", "confirmed_entries_by_object", "T001"], "value": count}],
                events=[r["event_id"] for r in results["events"]["records"]])
        model = MockToolCallingModel(handler)
        result = self.ask("How many times did the truck enter?", model=model)
        self.assertEqual(result["agent_mode"], "LLM")
        self.assertIsNone(result["fallback_reason"])
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(len(model.tools), 5)
        self.assertIn("T001 entered twice", result["response"])
        self.assertEqual([t["tool"] for t in result["trace"] if "tool" in t],
                         ["query_events", "get_session_statistics"])

    def test_deterministic_and_mocked_ai_one_sentence_summary(self):
        self.seed()
        local = run_agent(self.storage, self.run_id, "SUMMARY", api_key="")
        self.assertTrue(local["response"].startswith("Deterministic summary:"))
        def handler(messages, call):
            if call == 1:
                return AIMessage(content="", tool_calls=[
                    {"name": "get_session_statistics", "args": {}, "id": "stats"},
                    {"name": "query_events", "args": {}, "id": "events"}])
            stats = self.tool_results(messages)["stats"]["statistics"]
            return self.answer("Across 7 frames, 3 objects made 4 visits with 1 security alert.",
                [{"source": "stats", "path": ["statistics", field], "value": stats[field]}
                 for field in ("frame_count", "unique_object_count", "event_count", "alert_count")])
        result = run_agent(self.storage, self.run_id, "SUMMARY", api_key="", model=MockToolCallingModel(handler))
        self.assertEqual(result["agent_mode"], "LLM")
        self.assertTrue(result["response"].startswith("AI summary:"))
        self.assertEqual(result["response"].count("."), 1)

    def test_ingest_without_alert_skips_model(self):
        scenario = self.fixture["scenarios"][0]
        model = MockToolCallingModel(lambda *_: self.fail("Unnecessary model invocation"))
        frame = {**scenario["frames"][0], "source": "CUSTOM"}
        result = run_agent(self.storage, self.run_id, "INGEST", frame=frame,
                           telemetry=scenario["telemetry"][0], config=self.config, model=model)
        self.assertEqual(result["processing_results"]["frame"]["source"], "CUSTOM")
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["frame_count"], 1)

    def test_committed_alert_survives_provider_failure_without_reingestion(self):
        scenario = self.fixture["scenarios"][2]
        def fail_provider(*_):
            self.assertEqual(self.storage.get_session_statistics(self.run_id)["alert_count"], 1)
            raise RuntimeError("private-provider-secret")
        model = MockToolCallingModel(fail_provider)
        result = run_agent(self.storage, self.run_id, "INGEST", frame=scenario["frames"][0],
                           telemetry=scenario["telemetry"][0], config=self.config, model=model)
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertNotIn("private-provider-secret", json.dumps(result))
        self.assertEqual(sum(t["node"] == "process_observation" for t in result["trace"]), 1)
        self.assertEqual(self.storage.get_session_statistics(self.run_id)["frame_count"], 1)
        following = run_agent(self.storage, self.run_id, "INGEST", frame=scenario["frames"][1],
                              telemetry=scenario["telemetry"][1], config=self.config, model=model)
        self.assertEqual(following["new_alerts"], [])
        self.assertEqual(following["model_calls"], 0)
        self.assertEqual(len(model.calls), 1)

    def test_all_scenarios_have_identical_security_outcomes_in_both_modes(self):
        for scenario in self.fixture["scenarios"]:
            results = []
            for mode in ("local", "mock"):
                run_id = scenario["scenario_id"] + mode
                result = run_agent(self.storage, run_id, "REPLAY", scenario=scenario, config=self.config,
                                   api_key="", model=self.triage_model() if mode == "mock" else None)
                actual = result["processing_results"]
                expected = scenario["expected"]
                for field in ("frame_count", "raw_detection_count", "event_count", "alert_count", "telemetry_warning_count"):
                    self.assertEqual(actual["statistics"][field], expected[field], (run_id, field))
                if expected["alert_count"] and mode == "mock":
                    self.assertEqual(result["agent_mode"], "LLM", result["fallback_reason"])
                results.append({"stats": actual["statistics"], "events": [
                    {k: v for k, v in r.items() if k != "run_id"} for r in actual["events"]], "alerts": [
                    {k: v for k, v in r.items() if k != "run_id"} for r in actual["alerts"]]})
            self.assertEqual(results[0], results[1])

    def test_grounding_rejects_wrong_counts_and_invalid_frame_references(self):
        self.seed()
        for invalid_reference in (False, True):
            def handler(messages, call):
                if call == 1:
                    return self.tool_reply("get_session_statistics", {}, "stats")
                count = 7 if invalid_reference else 999
                return self.answer(f"There are {count} frames.",
                    [{"source": "stats", "path": ["statistics", "frame_count"], "value": count}],
                    frames=[999] if invalid_reference else [])
            result = self.ask("How many frames are there?", model=MockToolCallingModel(handler))
            self.assertEqual(result["agent_mode"], "DETERMINISTIC")
            self.assertIn("7 frames", result["response"])
            self.assertTrue(any(t.get("grounding") == "REJECTED" for t in result["trace"]))

    def test_malformed_model_response_recovers(self):
        self.seed()
        model = MockToolCallingModel(lambda *_: AIMessage(content="not a JSON answer"))
        result = self.ask("How many frames?", model=model)
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertIn("7 frames", result["response"])

    def test_tool_round_limit_stops_unbounded_model(self):
        self.seed()
        model = MockToolCallingModel(lambda messages, call: self.tool_reply(
            "get_session_statistics", {}, f"stats-{call}"))
        result = self.ask("How many frames?", model=model)
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertEqual(len(model.calls), 5)
        self.assertLessEqual(result["iteration_count"], 7)
        self.assertEqual(sum(t.get("tool") == "get_session_statistics" and t["mode"] == "LLM"
                             for t in result["trace"]), 4)

    def test_tools_validate_arguments_and_report_truncation(self):
        self.seed()
        tools = build_agent_tools(self.storage, self.run_id)
        self.assertEqual(set(tools), {"query_frames", "query_events", "get_alerts",
                                     "get_event_evidence", "get_session_statistics"})
        for arguments in ({"run_id": "other"}, {"limit": 51}, {"limit": True},
                          {"zone": "INVALID"}, {"sql": "DELETE FROM frames"}):
            with self.assertRaises(ValueError):
                tools["query_frames"].invoke(arguments)
        page = tools["query_frames"].invoke({"limit": 1})
        self.assertFalse(page["complete"])
        self.assertTrue(page["has_more"])
        self.assertEqual(page["next_offset"], 1)
        self.assertFalse(tools["query_frames"].invoke({"offset": 99})["complete"])

    def test_partial_page_cannot_ground_total_count(self):
        self.seed()
        def handler(messages, call):
            if call == 1:
                return self.tool_reply("query_frames", {"limit": 1}, "frames")
            return self.answer("There is 1 frame.",
                [{"source": "frames", "path": ["returned_count"], "value": 1}], frames=[1])
        result = self.ask("How many frames?", model=MockToolCallingModel(handler))
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertIn("7 frames", result["response"])

    def test_run_isolation_discards_foreign_conversation(self):
        self.seed()
        history = self.ask("How many times did the truck enter?")["history"]
        self.seed(0, "other")
        result = run_agent(self.storage, "other", "QUESTION", question="How many times did that truck enter?",
                           history=history, api_key="")
        self.assertNotIn("twice", result["response"])
        tools = build_agent_tools(self.storage, "other")
        self.assertEqual(tools["get_session_statistics"].invoke({})["statistics"]["frame_count"], 6)
        graph = build_agent_graph(self.storage, "other", api_key="")
        with self.assertRaisesRegex(ValueError, "different run"):
            graph.invoke({"run_id": self.run_id, "task": "SUMMARY"})

    def test_unknown_objects_and_unsupported_questions_do_not_invent_answers(self):
        self.seed()
        unknown = self.ask("How many times did T999 enter?")
        self.assertEqual(unknown["grounding_status"], "INSUFFICIENT")
        unrelated = self.ask("Why was an alert generated for T001?")
        self.assertEqual(unrelated["grounding_status"], "INSUFFICIENT")
        self.assertNotIn("P002 was observed", unrelated["response"])
        unsupported = self.ask("What will tomorrow's weather be?")
        self.assertEqual(unsupported["grounding_status"], "INSUFFICIENT")
        result = self.ask("How many frames?", history={"run_id": self.run_id, "messages": None})
        self.assertIn("7 frames", result["response"])

    def test_failure_after_retrieval_preserves_evidence(self):
        self.seed()
        def handler(messages, call):
            if call == 1:
                return self.tool_reply("get_session_statistics", {}, "stats")
            self.assertIn("stats", self.tool_results(messages))
            raise TimeoutError("private error details")
        result = self.ask("How many frames?", model=MockToolCallingModel(handler))
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertEqual(sum(t.get("tool") == "get_session_statistics" for t in result["trace"]), 1)
        self.assertIn("7 frames", result["response"])

    def test_environment_model_configuration_without_live_request(self):
        self.seed()
        model = MockToolCallingModel(lambda *_: (_ for _ in ()).throw(TimeoutError()))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-placeholder", "OPENAI_MODEL": "configured-model"}):
            with patch("engine.ChatOpenAI", return_value=model) as factory:
                result = run_agent(self.storage, self.run_id, "SUMMARY", api_key="test-placeholder")
        self.assertEqual(result["agent_mode"], "DETERMINISTIC")
        self.assertEqual(factory.call_args.kwargs["model"], "configured-model")
        self.assertEqual(factory.call_args.kwargs["timeout"], 15)
        self.assertEqual(factory.call_args.kwargs["max_retries"], 0)
        self.assertEqual(len(model.tools), 5)


class ApplicationTests(unittest.TestCase):
    def test_custom_unknown_person_extends_visit_across_connections_and_alerts(self):
        from app import custom_records, perform_action
        fixture = load_scenarios()
        config = fixture["config"]
        state = {"run_id": "custom-loitering", "history": None, "warnings": [], "safety_warnings": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.sqlite"
            for index in range(6):
                storage = Storage(path)
                try:
                    frame, telemetry = custom_records(storage, state["run_id"], config,
                        description="Person in a blue jacket at the main gate.", object_id="P009",
                        object_type="PERSON", action="ENTER", authorization="Unknown", zone="MAIN_GATE",
                        advance=36000 if index == 0 else 15, battery=80, altitude=30)
                    result = perform_action(storage, state, "INGEST", config, frame=frame,
                                            telemetry=telemetry, api_key="")
                    events = storage.query_events(state["run_id"])
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0]["observation_count"], index + 1)
                    self.assertIsNone(events[0]["authorized"])
                    alerts = storage.get_alerts(state["run_id"])
                    self.assertEqual(len(alerts), int(index >= 4))
                    if alerts:
                        self.assertEqual(alerts[0]["rule_id"], "AFTER_HOURS_LOITERING")
                        self.assertEqual(alerts[0]["trigger_frame_id"], 5)
                        self.assertEqual(alerts[0]["evidence_frame_ids"], [1, 2, 3, 4, 5])
                finally:
                    storage.close()

    def test_custom_chat_submission_does_not_submit_preset(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": "", "OPENAI_API_KEY": ""}):
            app = self.make_app()
            question = "tell me about blue jacket person"
            app.chat_input[0].set_value(question).run()
            self.assertFalse(app.exception)
            self.assertEqual([m["content"] for m in app.session_state["chat"] if m["role"] == "user"], [question])
            app.run()
            self.assertEqual(len(app.session_state["chat"]), 2)

    def test_groq_configuration_and_failure_fallback(self):
        storage = Storage()
        self.addCleanup(storage.close)
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-placeholder", "GROQ_MODEL": "test-model"}):
            with patch("engine.ChatGroq") as factory:
                factory.return_value.bind_tools.return_value.invoke.side_effect = TimeoutError("private")
                result = run_agent(storage, "groq-test", "SUMMARY")
                self.assertEqual(factory.call_args.kwargs["model"], "test-model")
                self.assertEqual(result["agent_mode"], "DETERMINISTIC")
                self.assertNotIn("private", json.dumps(result))
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            result = run_agent(storage, "groq-test", "SUMMARY")
            self.assertEqual(result["model_calls"], 0)

    def test_battery_warning_only_for_valid_matched_low_battery(self):
        fixture = load_scenarios()
        for battery, missing, expected in ((14.9, False, 1), (15, False, 0), (10, True, 0)):
            storage = Storage()
            try:
                scenario = fixture["scenarios"][0]
                if not missing:
                    ingest_telemetry(storage, "battery", {**scenario["telemetry"][0], "battery_pct": battery})
                result = process_frame(storage, "battery", scenario["frames"][0], fixture["config"])
                self.assertEqual(len(result["safety_warnings"]), expected)
                self.assertEqual(result["alerts"], [])
            finally:
                storage.close()

    def make_app(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
        self.addCleanup(lambda: app.session_state["workspace"].cleanup())
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def button(app, label):
        return next(widget for widget in app.button if widget.label == label)

    def test_dashboard_presets_reruns_search_and_reset(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "", "GROQ_API_KEY": ""}):
            app = self.make_app()
            for index, expected in enumerate(load_scenarios()["scenarios"]):
                next(w for w in app.selectbox if w.label == "Preset scenario").select(index).run()
                self.button(app, "Run Scenario").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["last_result"]["processing_results"]["statistics"]["event_count"], expected["expected"]["event_count"])
                app.run()
                storage = Storage(app.session_state["db_path"])
                try:
                    self.assertEqual(storage.get_session_statistics(app.session_state["run_id"])["frame_count"], expected["expected"]["frame_count"])
                finally:
                    storage.close()
            next(w for w in app.text_input if w.label == "Exact object ID").input("T003").run()
            # Explorer is the final dataframe before any chat output in this run.
            self.assertEqual(list(app.dataframe[-1].value["Frame"]), [1, 2, 3])
            next(w for w in app.selectbox if w.label == "Monitoring zone filter").select("RESTRICTED_STORAGE")
            next(w for w in app.text_input if w.label == "From local time").input("2026-12-24 23:10:15")
            next(w for w in app.text_input if w.label == "To local time").input("2026-12-24 23:10:15").run()
            self.assertEqual(list(app.dataframe[-1].value["Frame"]), [2])
            prior_run = app.session_state["run_id"]
            self.button(app, "Reset Session").click().run()
            self.assertNotEqual(prior_run, app.session_state["run_id"])
            self.assertEqual(app.metric[0].value, "0")
            self.assertIsNone(app.session_state["history"])

    def test_dashboard_step_inject_chat_and_session_isolation(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "", "GROQ_API_KEY": ""}):
            app = self.make_app()
            next(w for w in app.selectbox if w.label == "Preset scenario").select(1).run()
            self.button(app, "Run Scenario").click().run()
            for question in ("How many times did the truck enter?", "Was that truck involved in an alert?"):
                next(w for w in app.selectbox if w.label == "Example questions").select(question).run()
                self.button(app, "Ask selected question").click().run()
            self.assertIn("No alert was associated with T001", app.session_state["chat"][-1]["content"])
            next(w for w in app.selectbox if w.label == "Monitoring zone").select("RESTRICTED_STORAGE")
            next(w for w in app.selectbox if w.label == "Authorization").select("Unauthorized")
            next(w for w in app.number_input if w.label == "Battery (%)").set_value(10.0)
            next(w for w in app.checkbox if w.label.startswith("I confirm")).check()
            self.button(app, "Inject observation").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "8")
            self.assertEqual(app.metric[3].value, "2")
            self.assertEqual(len(app.session_state["safety_warnings"]), 1)
            next(w for w in app.checkbox if w.label == "Omit new telemetry sample").check()
            next(w for w in app.checkbox if w.label == "Empty frame (no detections)").check()
            self.button(app, "Inject observation").click().run()
            self.assertEqual(app.session_state["latest_processing"]["fusion_status"], "STALE")
            self.assertEqual(app.session_state["latest_processing"]["frame"]["detections"], [])
            other = self.make_app()
            self.assertNotEqual(app.session_state["db_path"], other.session_state["db_path"])
            self.assertEqual(other.metric[0].value, "0")
            self.button(other, "Next preset frame").click().run()
            other.run()
            self.assertEqual(other.metric[0].value, "1")
            self.button(other, "Next preset frame").click().run()
            self.assertEqual(other.metric[0].value, "2")


def run_experiments() -> dict:
    """Explicit CLI benchmark; never called by tests or application startup."""
    from statistics import median
    from time import perf_counter
    from engine import _after_hours
    fixture = load_scenarios()
    config = fixture["config"]
    report = {}
    storage = Storage()
    try:
        results = [run_agent(storage, s["scenario_id"], "REPLAY", scenario=s, config=config, api_key="")["processing_results"]
                   for s in fixture["scenarios"]]
        normal, midnight, breach = results
        counts = normal["statistics"]
        report["consolidation"] = {"raw_detections": counts["raw_detection_count"],
            "events": counts["event_count"], "reduction_pct": 100 * (1 - counts["event_count"] / counts["raw_detection_count"]),
            "false_positive_security_alerts": len(normal["alerts"])}
        candidates = []
        for result in midnight["frame_results"]:
            frame = result["frame"]
            if result["zone"] == "MAIN_GATE" and _after_hours(frame["timestamp"], config):
                candidates.extend({"object_id": d["object_id"], "frame_id": frame["frame_id"], "timestamp": frame["timestamp"]}
                    for d in frame["detections"] if d["object_type"] == "PERSON" and d["action"] in ("ENTER", "PRESENT"))
        expected = fixture["scenarios"][1]["expected"]["alerts"]
        truth_objects = {a["object_id"] for a in expected}
        candidate_objects = {c["object_id"] for c in candidates}
        actual = midnight["alerts"]
        report["temporal"] = {"baseline_candidates": len(candidates),
            "baseline_false_positive_incidents": len(candidate_objects - truth_objects),
            "baseline_repeated_candidates": len(candidates) - len(candidate_objects),
            "premature_candidates": sum(not any(a["object_id"] == c["object_id"] and c["timestamp"] >= a["trigger_timestamp"] for a in expected) for c in candidates),
            "actual_alerts": len(actual), "actual_false_positive_incidents": sum(
                not any(a["rule_id"] == t["rule_id"] and a["trigger_frame_id"] == t["trigger_frame_id"] for t in expected) for a in actual),
            "actual_duplicates": len(actual) - len({(a["event_id"], a["rule_id"]) for a in actual}),
            "truck_entries": midnight["statistics"]["confirmed_entries_by_object"].get("T001", 0),
            "trigger_timestamp": actual[0]["timestamp"], "correct_trigger": actual[0]["timestamp"] == expected[0]["trigger_timestamp"]}
        expected = fixture["scenarios"][2]["expected"]["alerts"]
        correct = sum(any(a["rule_id"] == t["rule_id"] and a["trigger_frame_id"] == t["trigger_frame_id"]
                          for t in expected) for a in breach["alerts"])
        report["fusion"] = {"valid_matches": sum(r["fusion_status"] == "MATCHED" for r in breach["frame_results"]),
            "missing": sum(r["fusion_status"] == "MISSING" for r in breach["frame_results"]),
            "stale": sum(r["fusion_status"] == "STALE" for r in breach["frame_results"]),
            "correct_alerts": correct, "incorrect_alerts": len(breach["alerts"]) - correct}
    finally:
        storage.close()
    report["retrieval"] = []
    for size in (100, 1000, 10000):
        storage = Storage()
        try:
            scenario = fixture["scenarios"][2]
            run_scenario(storage, "benchmark", scenario, config)
            with storage.transaction():
                for frame_id in range(7, size + 1):
                    timestamp = (datetime(2026, 12, 25, tzinfo=timezone.utc) + timedelta(seconds=15 * frame_id)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
                    storage.insert_frame("benchmark", {"frame_id": frame_id, "timestamp": timestamp,
                        "source": "CUSTOM", "description": "Synthetic observation outside the target incident window.",
                        "detections": [{"object_id": "T003", "object_type": "TRUCK", "label": "Synthetic truck",
                                        "action": "PRESENT", "authorized": None}]})
            start, end = scenario["frames"][0]["timestamp"], scenario["frames"][2]["timestamp"]
            def baseline():
                loaded = []
                for offset in range(0, size, 200):
                    loaded.extend(storage.query_frames("benchmark", limit=200, offset=offset))
                matches = [f for f in loaded if start <= f["timestamp"] <= end and
                           any(d["object_id"] == "T003" for d in f["detections"])]
                return matches, loaded
            def proposed():
                records = storage.query_frames("benchmark", start_timestamp=start, end_timestamp=end, object_id="T003", limit=200)
                return records, records
            row = {"dataset_frames": size}
            for name, retrieve in (("baseline", baseline), ("sqlite", proposed)):
                records, loaded = retrieve()  # warm-up, excluded from timings
                self_check = [f["frame_id"] for f in records]
                assert self_check == [1, 2, 3], self_check
                samples = []
                for _ in range(10):
                    before = perf_counter()
                    matched, _ = retrieve()
                    samples.append((perf_counter() - before) * 1000)
                    assert [f["frame_id"] for f in matched] == self_check
                row[name] = {"median_ms": round(median(samples), 3), "records_loaded": len(loaded),
                             "json_bytes_loaded": len(json.dumps(loaded).encode("utf-8"))}
            row["matching_frame_ids"] = self_check
            report["retrieval"].append(row)
        finally:
            storage.close()
    return report


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--experiments"]:
        print(json.dumps(run_experiments(), indent=2))
    else:
        unittest.main()
