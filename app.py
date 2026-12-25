"""Session-isolated Streamlit operations console for simulated observations."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import streamlit as st

from engine import ACTIONS, OBJECT_TYPES, ZONES, _property_timezone, run_agent
from storage import Storage


QUESTIONS = ["What objects were observed?", "How many times did the truck enter?",
             "Was that truck involved in an alert?", "Why was the loitering alert generated?",
             "Show the supporting evidence.", "Summarize this monitoring session."]


def reset_session(state) -> None:
    """Only paths created for this session are used; no live connection is retained."""
    if "workspace" not in state:
        state["workspace"] = tempfile.TemporaryDirectory(prefix="aeroguard-")
    database = Path(state["workspace"].name) / "monitoring.sqlite"
    if database.exists():
        database.unlink()
    state.update(db_path=str(database), run_id=uuid4().hex, history=None, chat=[],
                 last_result=None, latest_processing=None, warnings=[], safety_warnings=[],
                 summary="Run a scenario or inject an observation to begin.", step_index=0,
                 active_scenario=None, custom_started=False)


def agent_options() -> dict:
    """Read secrets at the boundary; never put credentials in session state or logs."""
    options = {}
    for name, argument in (("GROQ_MODEL", "model_name"),):
        value = os.environ.get(name)
        if not value:
            try:
                value = st.secrets.get(name)
            except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
                value = None
        if value:
            options[argument] = value
    return options


def perform_action(storage, state, task, config, **kwargs) -> dict:
    """Called only by explicit UI actions, never by passive Streamlit reruns."""
    result = run_agent(storage, state["run_id"], task, config=config,
                       history=state["history"] if task == "QUESTION" else None, **kwargs)
    state["last_result"] = result
    if task == "QUESTION":
        state["history"] = result["history"]
        state["chat"] = (state["chat"] + [{"role": "user", "content": kwargs["question"]},
                         {"role": "assistant", "content": result["response"]}])[-24:]
    if task == "SUMMARY":
        state["summary"] = result["response"]
    processing = result["processing_results"]
    if processing:
        frames = processing.get("frame_results", [processing])
        state["latest_processing"] = frames[-1] if frames else None
        state["warnings"] += processing["warnings"]
        state["safety_warnings"] += processing.get("safety_warnings", [])
        # A local summary updates after each write without an extra provider request.
        state["summary"] = run_agent(storage, state["run_id"], "SUMMARY", api_key="")["response"]
    return result


def custom_records(storage, run_id, config, *, description, object_id, object_type,
                   action, authorization, zone, advance, battery, altitude,
                   empty=False, missing=False) -> tuple[dict, dict | None]:
    latest = storage.get_latest_frame(run_id)
    base = (datetime.fromisoformat(latest["timestamp"].replace("Z", "+00:00")) if latest else
            datetime.fromisoformat(config["simulated_local_date"] + "T12:00:00").replace(tzinfo=_property_timezone(config["property_timezone"])))
    if advance <= 0:
        raise ValueError("Time advancement must be positive.")
    timestamp = (base + timedelta(seconds=advance)).astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    frame = {"frame_id": latest["frame_id"] + 1 if latest else 1, "timestamp": timestamp,
             "source": "CUSTOM", "description": description, "detections": [] if empty else [{
                 "object_id": object_id, "object_type": object_type, "label": f"Simulated {object_type.lower()} {object_id}",
                 "action": action, "authorized": {"Authorized": True, "Unauthorized": False, "Unknown": None}[authorization]}]}
    telemetry = None if missing else {"telemetry_id": storage.get_next_telemetry_id(run_id),
        "timestamp": timestamp, "latitude": 18.5204, "longitude": 73.8567, "altitude_m": altitude,
        "battery_pct": battery, "heading_deg": 90.0, "zone": zone}
    return frame, telemetry


def local_time(value, config):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
        _property_timezone(config["property_timezone"])).strftime("%d %b %Y %H:%M:%S %Z")


def display_frames(frames, config):
    if not frames:
        st.info("No matching observations.")
        return
    st.dataframe([{"Frame": f["frame_id"], "Local time": local_time(f["timestamp"], config),
                   "Zone": f["zone"], "Source": f["source"], "Description": f["description"],
                   "Detections": json.dumps(f["detections"])} for f in frames], hide_index=True, width="stretch")


def render_operations(storage, state, config):
    latest = state["latest_processing"]
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Simulated telemetry")
        if latest:
            st.caption(f"{latest['fusion_status']} · {local_time(latest['frame']['timestamp'], config)}")
            st.metric("Monitoring zone", latest["zone"])
            telemetry = latest["matched_telemetry"]
            cols = st.columns(3)
            for col, label, value in zip(cols, ["Battery", "Altitude", "Heading"],
                    [f"{telemetry['battery_pct']:g}%", f"{telemetry['altitude_m']:g} m", f"{telemetry['heading_deg']:g}°"] if telemetry else ["Unknown"] * 3):
                col.metric(label, value)
            if telemetry is None:
                st.warning(f"{latest['fusion_status']} telemetry; location is UNKNOWN. Last sample age: {latest['telemetry_age_seconds']} seconds.")
            for warning in latest.get("safety_warnings", []):
                st.warning("Safety advisory · " + warning["message"])
        else:
            st.info("Awaiting simulated observations.")
    with right:
        st.subheader("Latest observation")
        if latest:
            st.caption(f"Frame {latest['frame']['frame_id']} · {latest['frame']['source']}")
            st.write(latest["frame"]["description"])
            if latest["frame"]["detections"]:
                st.dataframe(latest["frame"]["detections"], hide_index=True, width="stretch")
            else:
                st.caption("No objects detected in this observation.")
    st.subheader("Observed visits")
    events = storage.query_events(state["run_id"], limit=500)
    st.caption("Chronological timeline · up to 500 visits · gaps are not confirmed exits")
    if events:
        st.dataframe([{"Event": e["event_id"], "Object": e["object_id"], "Type": e["object_type"],
            "Zone": e["zone"], "First seen": local_time(e["first_seen_at"], config),
            "Last seen": local_time(e["last_seen_at"], config), "Observations": e["observation_count"],
            "Entry confirmed": e["entry_confirmed"], "Status": e["status"], "End reason": e["end_reason"]}
            for e in events], hide_index=True, width="stretch")


def render_alerts(storage, state, config):
    alerts = storage.get_alerts(state["run_id"], limit=200)
    st.caption("Authoritative deterministic security alerts · up to 200 records")
    if not alerts:
        st.success("No security alerts recorded.")
    for alert in alerts:
        with st.expander(f"{alert['severity']} · Alert {alert['alert_id']} · {alert['rule_id']}"):
            st.error(alert["message"])
            st.caption(local_time(alert["timestamp"], config))
            st.write(alert["reason"])
            st.info(alert["recommendation"])
            st.caption(f"Event {alert['event_id']} · Trigger frame {alert['trigger_frame_id']}")
            display_frames([storage.get_frame(state["run_id"], fid) for fid in alert["evidence_frame_ids"]], config)
    with st.expander(f"Data quality · {len(state['warnings'])} warnings"):
        st.json(state["warnings"])
    with st.expander(f"Flight safety · {len(state['safety_warnings'])} advisories"):
        st.json(state["safety_warnings"])
        st.caption("Operator review only. This prototype does not command a drone.")


def render_explorer(storage, state, config):
    a, b, c = st.columns(3)
    identity = a.text_input("Exact object ID", key="search_object")
    category = b.selectbox("Category", ["All", *OBJECT_TYPES])
    zone = c.selectbox("Monitoring zone filter", ["All", *ZONES])
    st.caption("Optional inclusive local time bounds (Asia/Kolkata); format YYYY-MM-DD HH:MM:SS")
    a, b = st.columns(2)
    start = a.text_input("From local time")
    end = b.text_input("To local time")
    page = st.number_input("Results page", min_value=1, step=1)
    def utc(value):
        if not value.strip():
            return None
        return datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=_property_timezone(
            config["property_timezone"])).astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    try:
        lower, upper = utc(start), utc(end)
        if lower and upper and lower > upper:
            raise ValueError("Start must precede end.")
        frames = storage.query_frames(state["run_id"], object_id=identity.strip() or None,
            object_type=None if category == "All" else category, zone=None if zone == "All" else zone,
            start_timestamp=lower, end_timestamp=upper, limit=51, offset=(page - 1) * 50)
        display_frames(frames[:50], config)
        st.caption(f"Page {page} · {len(frames[:50])} observations" + (" · More results available" if len(frames) > 50 else ""))
    except ValueError:
        st.error("Enter valid local timestamps, with From no later than To.")


def render_injector(storage, state, config, options):
    st.subheader("Inject a simulated observation")
    st.caption("Manual structured input · location is simulation metadata · time advances from the latest frame")
    with st.form("injector"):
        description = st.text_area("Frame description", value="T009 TRUCK ENTER observed at the monitoring zone.")
        a, b, c = st.columns(3)
        object_id = a.text_input("Object ID", value="T009")
        object_type = b.selectbox("Object type", OBJECT_TYPES, index=1)
        action = c.selectbox("Action", ACTIONS)
        a, b = st.columns(2)
        authorization = a.selectbox("Authorization", ["Unknown", "Authorized", "Unauthorized"])
        zone = b.selectbox("Monitoring zone", ZONES)
        a, b, c = st.columns(3)
        advance = a.number_input("Advance simulated seconds", min_value=1, max_value=86400, value=15)
        battery = b.number_input("Battery (%)", min_value=0.0, max_value=100.0, value=80.0)
        altitude = c.number_input("Altitude (m)", min_value=0.0, max_value=500.0, value=30.0)
        empty = st.checkbox("Empty frame (no detections)")
        missing = st.checkbox("Omit new telemetry sample")
        st.caption("If a previous sample is still within 2 seconds, it remains a valid match; otherwise telemetry is stale or missing.")
        confirmed = st.checkbox("I confirm these structured observation fields.")
        submitted = st.form_submit_button("Inject observation", type="primary")
    if submitted:
        if not confirmed:
            st.warning("Confirm the structured fields before ingestion.")
        else:
            try:
                frame, telemetry = custom_records(storage, state["run_id"], config, description=description,
                    object_id=object_id, object_type=object_type, action=action, authorization=authorization,
                    zone=zone, advance=advance, battery=battery, altitude=altitude, empty=empty, missing=missing)
                perform_action(storage, state, "INGEST", config, frame=frame, telemetry=telemetry, **options)
                state["custom_started"] = True
                st.rerun()
            except ValueError as error:
                st.error(str(error))


def render_analyst(storage, state, config, options):
    st.subheader("AI security analyst")
    example = st.selectbox("Example questions", QUESTIONS)
    ask_example = st.button("Ask selected question", key="ask_preset_question")
    for message in state["chat"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    question = st.chat_input("Ask about observations, repeat visits or security evidence", key="custom_analyst_question")
    # Custom submission takes precedence even if another widget reports a click.
    submitted_question = question.strip() if question is not None else (example if ask_example else None)
    if submitted_question:
        with st.spinner("Retrieving evidence…"):
            perform_action(storage, state, "QUESTION", config, question=submitted_question, **options)
        st.rerun()


def main():
    st.set_page_config(page_title="AeroGuard AI", page_icon="🛡️", layout="wide")
    st.markdown("<style>.block-container{padding-top:2rem} [data-testid=stMetric]{border:1px solid #64748b40;border-radius:10px;padding:14px} h1{letter-spacing:-1px}</style>", unsafe_allow_html=True)
    fixture = json.loads(Path(__file__).with_name("scenarios.json").read_text(encoding="utf-8"))
    config, state = fixture["config"], st.session_state
    if "run_id" not in state:
        reset_session(state)
    options = agent_options()
    st.title("AeroGuard AI")
    st.caption("SECURITY OPERATIONS · Simulated drone monitoring prototype · No live hardware or camera feed")
    with st.sidebar:
        st.subheader("Mission control")
        index = st.selectbox("Preset scenario", range(len(fixture["scenarios"])),
                             format_func=lambda i: fixture["scenarios"][i]["name"])
        scenario = fixture["scenarios"][index]
        st.write(scenario["description"])
        replay = st.button("Run Scenario", type="primary", width="stretch")
        step = st.button("Next preset frame", width="stretch", disabled=state["custom_started"] or (
            state["active_scenario"] == scenario["scenario_id"] and state["step_index"] >= len(scenario["frames"])))
        reset = st.button("Reset Session", width="stretch")
        st.caption("Running a scenario starts a fresh run. After custom injection, restart to step through a preset.")
    if reset or replay or (step and state["active_scenario"] != scenario["scenario_id"]):
        reset_session(state)
    storage = Storage(state["db_path"])
    try:
        if replay:
            with st.spinner("Processing scenario through LangGraph…"):
                perform_action(storage, state, "REPLAY", config, scenario=scenario, **options)
            state["active_scenario"], state["step_index"] = scenario["scenario_id"], len(scenario["frames"])
            st.rerun()
        elif step:
            frame = scenario["frames"][state["step_index"]]
            telemetry = next((t for t in scenario["telemetry"] if t["timestamp"] == frame["timestamp"]), None)
            perform_action(storage, state, "INGEST", config, frame=frame, telemetry=telemetry, **options)
            state["active_scenario"] = scenario["scenario_id"]
            state["step_index"] += 1
            st.rerun()
        stats = storage.get_session_statistics(state["run_id"])
        st.caption(f"Run {state['run_id'][:8]} · Property time: Asia/Kolkata · {state['active_scenario'] or 'Custom / idle'}")
        for column, label, field in zip(st.columns(5), ["Indexed frames", "Observed objects", "Visits", "Security alerts", "Data-quality warnings"],
                ["frame_count", "unique_object_count", "event_count", "alert_count", "unmatched_telemetry_frame_count"]):
            column.metric(label, stats[field])
        st.info(state["summary"])
        if st.button("Refresh analyst summary"):
            perform_action(storage, state, "SUMMARY", config, **options)
            st.rerun()
        operations, alerts, explorer, analyst, injector = st.tabs(["Overview", "Alerts & safety", "Frame explorer", "AI analyst", "Custom injector"])
        with operations:
            render_operations(storage, state, config)
        with alerts:
            render_alerts(storage, state, config)
        with explorer:
            render_explorer(storage, state, config)
        with analyst:
            render_analyst(storage, state, config, options)
        with injector:
            render_injector(storage, state, config, options)
        result = state["last_result"]
        if result:
            mode = "LLM" if result["agent_mode"] == "LLM" else "Deterministic Agent"
            st.caption(f"Last agent action · {mode} · Grounding: {result['grounding_status']}")
            if result["fallback_reason"]:
                st.caption(result["fallback_reason"])
            with st.expander("Agent execution trace & evidence"):
                st.write(result["response"])
                st.json(result["evidence"])
                st.json(result["trace"])
    except ValueError as error:
        st.error(str(error))
    except Exception:
        st.error("The operation could not finish. Committed observations are preserved; reset the session to restart if necessary.")
    finally:
        storage.close()


if __name__ == "__main__":
    main()
