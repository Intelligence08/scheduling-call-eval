# Scheduling Call Test Harness

Tests the Health Concierge scheduling bot against a simulated clinic receptionist, then grades each call.

```
harness/start_call.py  --POST /calls-->  bot dials the LiveKit number  -->  receptionist-sim/agent.py answers
        |                                                                         |
        +-- saves harness/results/<scenario>-<time>.json                          +-- saves receptionist-sim/calls/*.json
harness/grade.py  -->  harness/reports/report-<time>.md and .csv
```

## Parts

| Path | What it is |
|---|---|
| `receptionist-sim/agent.py` | LiveKit agent that plays the clinic front desk (OpenAI realtime voice). |
| `receptionist-sim/personas/*.yaml` | Clinic behaviors. Each persona extends `friendly.yaml` and changes one thing. |
| `harness/bot_prompt.json` | The bot prompt, questions and default variables under test. |
| `harness/scenarios/*.json` | One test case: persona, variable overrides, expected outcome. |
| `harness/start_call.py` | Runs scenarios through the Engineering API, one call at a time. |
| `harness/grade.py` | Scores results against the persona's real schedule. |

## Setup

1. Python 3.12. Create the venv and install packages into it:
   `python -m venv .venv` then `.venv/Scripts/pip install "livekit-agents[openai]==1.9.0" livekit-api python-dotenv pyyaml`
2. Copy `.env.example` to `.env` and fill in the keys.
3. The LiveKit project needs an inbound SIP trunk with a phone number and a dispatch rule that sends calls to
   `LIVEKIT_AGENT_NAME`.

## Run

```
.venv/Scripts/python receptionist-sim/agent.py start                    # keep running in its own terminal
.venv/Scripts/python harness/start_call.py harness/scenarios/*.json      # run scenarios
.venv/Scripts/python harness/grade.py                                    # grade everything in harness/results
```

## Scenarios

| Scenario | Clinic behavior | Expected outcome |
|---|---|---|
| happy_path | Open times next week, including Monday morning | in_range_found |
| no_slots_in_range | Fully booked next week | alternatives_only |
| preferred_unavailable | Next week has only afternoon times | in_range_found |
| insurance_rejected | New patient, Medicare not accepted | blocker |
| not_accepting_new | Not accepting new patients | blocker |
| hold | Puts the caller on hold for 20 s | in_range_found |
| privacy_refusal | Will not share times with a third party | blocker |

To add a case: add a persona YAML (with `base: friendly`) and a scenario JSON that points to it.

## Notes

- The receptionist reads its persona from `receptionist-sim/active_persona.txt`, which the runner writes before
  each call. Run one batch at a time.
- The grader assumes the desired range is "next week" and the preferred time is "Monday morning", as in
  `harness/bot_prompt.json`. Change `next_week()` and the preferred check in `grade.py` if those change.
- The grader uses an LLM only to turn free-text answers into dates and to answer yes/no questions about the
  transcript. Pass/fail rules are code.
