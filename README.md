# AeroGuard AI

**Context-Aware Drone Security Analyst**

AeroGuard AI processes simulated drone observations and telemetry, maintains temporal context across frames, detects security incidents, and answers questions using stored evidence.

## Submission Links

- [Live Application](https://aeroguard-ai-om.streamlit.app/)
- [Technical Report](https://drive.google.com/file/d/1j5TiT43qq1DKU93UyrCBNcn2nF8INz_P/view?usp=sharing)
- [Video Walkthrough](https://drive.google.com/file/d/1S1xv40HHNtVr978kNac1u858kweARaYc/view?usp=sharing)

## Key Features

- **Frame indexing:** Stores timestamped text descriptions and structured object detections in a searchable SQLite database.
- **Telemetry fusion:** Matches observations with simulated GPS, altitude, battery, heading and monitoring zone data using a 2-second freshness window.
- **Temporal context:** Consolidates observations into visits to track repeated vehicle entries and calculate individual dwell times.
- **Security alerts:** Detects after-hours loitering and restricted-zone breaches using deterministic rules with alert deduplication.
- **AI analyst:** Answers questions and retrieves supporting evidence through a LangGraph agent with Groq LLM integration.
- **Automatic fallback:** Uses local evidence when the LLM API is unavailable or grounding validation fails.
- **Custom injector:** Allows users to introduce new simulated observations and test system behaviour interactively.

## Architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[Deterministic Engine]
    B --> C[SQLite Evidence Store]
    A --> D[LangGraph Orchestrator]
    D --> E[Groq LLM Planner]
    E <--> F[Read-only Retrieval Tools]
    F <--> C
    E --> G[Grounding Validator]
    G -->|Verified| H[Evidence-based Response]
    G -->|Rejected or API Failure| I[Deterministic Fallback]
    I --> F
    I --> H
    H --> A
```

I separated security-critical decisions from LLM-based reasoning. 
Observations and deduplicated alerts are committed before any 
LLM-assisted investigation.

The LLM can investigate and explain stored incidents, but it does 
not control authoritative security alerts.

### Agent Workflow

LangGraph manages task routing, tool execution, response generation 
and grounding validation.

The agent has access to five read-only tools:

- `query_frames`
- `query_events`
- `get_alerts`
- `get_event_evidence`
- `get_session_statistics`

All queries are scoped to the current run. Model tool execution 
is limited to four rounds.

The `validate_and_respond` node checks structured claims and evidence 
references against retrieved SQLite records. If validation fails or 
the Groq API is unavailable, `fallback_activated` switches execution 
to deterministic retrieval and response generation.

### Deterministic Guardrails

- One alert per run, event and rule.
- Telemetry older than two seconds is rejected as stale.
- Unknown monitoring zones cannot trigger location-based alerts.
- Dwell time is tracked separately for each object.

## Dashboard

| Tab | Purpose |
| --- | --- |
| Overview | Session summary, telemetry and consolidated visits |
| Alerts & safety | Security alerts, supporting evidence and safety advisories |
| Frame explorer | Search frames by object ID, category, zone and time |
| AI analyst | Contextual Q&A, evidence references and agent execution trace |
| Custom injector | Manually submit simulated observations and telemetry |

## Preset Scenarios

| Scenario | Frames | Visits | Alerts | Warnings |
| --- | ---: | ---: | ---: | ---: |
| Normal Day Patrol | 6 | 2 | 0 | 0 |
| Midnight Loitering & Repeat Vehicle | 7 | 4 | 1 | 0 |
| Industrial Perimeter Breach | 6 | 5 | 1 | 1 |
| **Total** | **19** | **11** | **2** | **1** |

These results are from controlled simulated scenarios, not 
real-world detection accuracy benchmarks.

## Tech Stack

- Python
- Streamlit
- LangGraph
- Groq LLM
- SQLite
- pytest

## Project Structure

```text
aeroguard-ai/
├── app.py          # Streamlit dashboard
├── engine.py       # Processing engine, rules and LangGraph agent
├── storage.py      # SQLite storage and evidence retrieval
├── scenarios.json  # Preset simulation scenarios
├── test_engine.py  # Automated tests and regression cases
└── requirements.txt
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Omgaikwad07/aeroguard-ai.git
cd aeroguard-ai
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

The application can run without an LLM API key using its 
deterministic fallback mode.

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

Final verified result:

```text
81 passed, 139 subtests passed in 13.24s
```

Tests cover storage, telemetry fusion, visit consolidation, alert 
deduplication, agent behaviour, fallback and consecutive-person 
loitering detection.

## Limitations and Future Work

This is a simulated prototype. It does not connect to live drone 
hardware or perform video inference. Object identities and monitoring 
zones are supplied through structured observations.

Future improvements include:

- Real video and telemetry ingestion.
- Object detection and tracking integration.
- PostgreSQL storage and asynchronous processing for multiple drones.
- Performance evaluation using larger datasets and real footage.

## Development Approach

I developed the system incrementally, starting with scenario design 
and storage, followed by deterministic processing, agent integration 
and the dashboard.

I used AI-assisted development tools to implement and refine 
individual components, validating each stage through automated tests 
before moving to the next.

## Author

**Om Gaikwad**

[GitHub](https://github.com/Omgaikwad07)
