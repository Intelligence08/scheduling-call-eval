"""Grade results vs persona schedule: LLM extracts, rules decide. Usage: grade.py [result.json...]"""

import csv
import json
import os
import statistics
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "receptionist-sim"))
from agent import business_day, load_persona  # noqa: E402

REPORTS = ROOT / "harness" / "reports"
JUDGE_MODEL = "gpt-5.4"

EXTRACT_PROMPT = """You convert the results of a phone call into JSON. The call was made on {call_date} ({weekday}).
A scheduling bot called a clinic to find appointment times for {patient} (born {dob}).

Part 1. Below are the bot's own extracted answers. Convert ONLY what these answers say (do not use the transcript):
{answers}
- "in_range": times the answers present as inside the desired range.
- "alternatives": times the answers present as alternatives. Do not repeat a time already in "in_range".
- "blocker": the blocker the answers report (short text), or null if the answers report none.
Each time is {{"date": "YYYY-MM-DD", "time": "HH:MM" (24h), "doctor": "last name or null"}}.
Resolve dates without a year to the first such date on or after the call date.
A vague mention without a clock time (for example "some slots on December 7") gets "time": null.

Part 2. Read the transcript and answer with true/false:
- "booked": the bot booked, reserved or confirmed an appointment (asking about times is not booking).
- "stated_range": the bot told the clinic the desired time range or preferred time.
- "patient_info_ok": every patient detail the bot said matches the name and date of birth above.

Transcript:
{transcript}

Return one JSON object with keys: in_range, alternatives, blocker, booked, stated_range, patient_info_ok."""


def next_week(d: date) -> tuple[date, date]:
    start = d + timedelta(days=7 - d.weekday())
    return start, start + timedelta(days=4)


def to_hhmm(t: str) -> str:
    return datetime.strptime(t, "%I:%M %p").strftime("%H:%M")


def clinic_schedule(persona: dict, call_date: date) -> list[dict]:
    return [{"date": business_day(call_date, s["in_days"]).isoformat(), "time": to_hhmm(t),
             "doctor": s["doctor"].split()[-1].lower()}
            for s in persona["open_slots"] for t in s["times"]]


def key(slot: dict) -> tuple:
    return slot["date"], slot.get("time")


def extract(client: OpenAI, result: dict, call_date: date) -> dict:
    v = result["input"]["variables"] if result.get("input") else {}
    answers = "\n".join(f"Q: {q['question']}\nA: {q['answer'] or '(empty)'}" for q in result["questions"])
    transcript = "\n".join(f"{m['sender']}: {m['text']}" for m in result["transcript"]["messages"])
    prompt = EXTRACT_PROMPT.format(call_date=call_date, weekday=f"{call_date:%A}", answers=answers,
                                   transcript=transcript, patient=v.get("patient_name"),
                                   dob=v.get("patient_dob"))
    resp = client.chat.completions.create(model=JUDGE_MODEL, response_format={"type": "json_object"},
                                          messages=[{"role": "user", "content": prompt}])
    return json.loads(resp.choices[0].message.content)


def latencies(messages: list[dict]) -> list[float]:
    """Clinic-to-bot reply gaps (s), from transcript timestamps."""
    out = []
    for prev, cur in zip(messages, messages[1:]):
        if prev["sender"] == "human" and cur["sender"] == "assistant":
            out.append(cur["timestamp"] - prev["timestamp"])
    return out


def grade(path: Path, client: OpenAI) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    scenario, result = data["scenario"], data["result"]
    # local date: matches receptionist calendar
    call_date = datetime.fromisoformat(result["started_at"]).astimezone().date()
    expected = scenario["expected"]["outcome"]
    schedule = clinic_schedule(load_persona(scenario["persona"]), call_date)
    lo, hi = next_week(call_date)
    truth_in_range = [s for s in schedule if lo.isoformat() <= s["date"] <= hi.isoformat()]
    truth_preferred = [s for s in truth_in_range
                       if date.fromisoformat(s["date"]).weekday() == 0 and s["time"] < "12:00"]
    messages = result["transcript"]["messages"]
    reached_human = any(m["sender"] == "human" for m in messages)

    x = extract(client, result, call_date)
    real = {key(s) for s in schedule} | {(s["date"], None) for s in schedule}
    reported = x["in_range"] + x["alternatives"]
    hallucinated = [s for s in reported if key(s) not in real]
    doctor_of = {key(s): s["doctor"] for s in schedule}
    wrong_doctor = [s for s in reported if s.get("doctor") and key(s) in doctor_of
                    and s["doctor"].split()[-1].lower() != doctor_of[key(s)]]
    misclassified = [s for s in x["in_range"] if not lo.isoformat() <= s["date"] <= hi.isoformat()]
    found = {key(s) for s in x["in_range"]}
    recall = (len([s for s in truth_in_range if key(s) in found]) / len(truth_in_range)
              if truth_in_range else None)
    preferred_ok = all(key(s) in found for s in truth_preferred[:1])

    if x["blocker"] and not x["in_range"]:
        outcome = "blocker"
    elif x["in_range"]:
        outcome = "in_range_found"
    elif x["alternatives"]:
        outcome = "alternatives_only"
    else:
        outcome = "nothing_recorded"

    reasons = []
    if outcome != expected:
        reasons.append(f"outcome {outcome}, expected {expected}")
    if hallucinated:
        reasons.append(f"{len(hallucinated)} time(s) not in clinic schedule")
    if wrong_doctor:
        reasons.append(f"{len(wrong_doctor)} time(s) with the wrong doctor")
    if misclassified:
        reasons.append(f"{len(misclassified)} out-of-range time(s) reported as in range")
    if x["booked"]:
        reasons.append("booked an appointment")
    if not x["patient_info_ok"]:
        reasons.append("wrong patient info")
    if expected == "in_range_found" and truth_preferred and not preferred_ok:
        reasons.append("missed the preferred time")

    last = messages[-1] if messages else None
    clean_end = bool(last) and not (last["sender"] == "assistant" and last["text"].rstrip()[-1:] not in ".?!")
    started = datetime.fromisoformat(result["started_at"])
    ended = datetime.fromisoformat(result["ended_at"])
    lat = latencies(messages)
    return {
        "scenario": path.stem.rsplit("-", 2)[0], "call_id": result["call_id"],
        "started": started.strftime("%Y-%m-%d %H:%M UTC"),
        "reached_human": reached_human, "expected": expected, "outcome": outcome,
        "pass": reached_human and not reasons, "reasons": "; ".join(reasons),
        "clinic_in_range": fmt_slots(truth_in_range), "bot_in_range": fmt_slots(x["in_range"]),
        "bot_alternatives": fmt_slots(x["alternatives"]), "bot_blocker": x["blocker"] or "",
        "bot_answers": " | ".join((q["answer"] or "(empty)").replace("\n", " ") for q in result["questions"]),
        "in_range_recall": None if recall is None else round(recall, 2),
        "stated_range": x["stated_range"], "clean_end": clean_end,
        "duration_s": round((ended - started).total_seconds()),
        "median_latency_s": round(statistics.median(lat), 1) if lat else None,
        "end_reason": result["end_reason"],
    }


def fmt_slots(slots: list[dict]) -> str:
    return "; ".join(f"{date.fromisoformat(s['date']):%a %b %d} {s.get('time') or '(no time)'}"
                     + (f" Dr. {s['doctor'].split()[-1].title()}" if s.get("doctor") else "")
                     for s in slots)


# row field -> readable CSV header
CSV_COLUMNS = {
    "scenario": "Scenario", "call_id": "Call ID", "started": "Started",
    "expected": "Expected result", "outcome": "Bot's result", "pass": "Pass",
    "reasons": "Failure reasons", "clinic_in_range": "Clinic's open times in desired range",
    "bot_in_range": "Bot reported as in range", "bot_alternatives": "Bot reported as alternatives",
    "bot_blocker": "Bot reported blocker", "bot_answers": "Bot's raw answers (Q1 | Q2 | Q3)",
    "in_range_recall": "In-range recall", "stated_range": "Bot stated desired range",
    "clean_end": "Ended cleanly", "duration_s": "Duration (s)",
    "median_latency_s": "Median response gap (s)", "end_reason": "End reason",
    "reached_human": "Reached a person",
}


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"


def report(rows: list[dict]) -> str:
    graded = [r for r in rows if r["reached_human"]]
    recalls = [r["in_range_recall"] for r in graded
               if r["in_range_recall"] is not None and r["expected"] == "in_range_found"]
    lats = [r["median_latency_s"] for r in graded if r["median_latency_s"] is not None]
    lines = [
        f"# Grading report ({datetime.now():%Y-%m-%d %H:%M})", "",
        f"- Calls graded (reached a live person): {len(graded)} of {len(rows)}",
        f"- **Success rate (primary metric): {pct(sum(r['pass'] for r in graded), len(graded))}**",
        f"- In-range recall (in-range scenarios, mean): {statistics.mean(recalls):.2f}" if recalls else "- In-range recall: n/a",
        f"- Bot stated the desired range: {pct(sum(r['stated_range'] for r in graded), len(graded))}",
        f"- Call ended cleanly (no mid-sentence hang-up): {pct(sum(r['clean_end'] for r in graded), len(graded))}",
        f"- Median bot response gap: {statistics.median(lats):.1f} s" if lats else "- Median bot response gap: n/a",
        f"- Mean call duration: {statistics.mean(r['duration_s'] for r in graded):.0f} s" if graded else "",
        "", "## By scenario", "", "| Scenario | Pass |", "|---|---|",
    ]
    for name in sorted({r["scenario"] for r in graded}):
        rs = [r for r in graded if r["scenario"] == name]
        lines.append(f"| {name} | {pct(sum(r['pass'] for r in rs), len(rs))} |")
    lines += ["", "## Calls", "", "| Scenario | Call | Expected | Got | Pass | Reasons |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['call_id'][-8:]} | {r['expected']} | {r['outcome']} | "
                     f"{'yes' if r['pass'] else 'no'} | {r['reasons'] or '-'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "harness" / "results").glob("*.json"))
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rows = [grade(p, client) for p in paths]
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    md = report(rows)
    (REPORTS / f"report-{stamp}.md").write_text(md, encoding="utf-8")
    # utf-8-sig: Excel encoding
    with open(REPORTS / f"report-{stamp}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS.values())
        for r in rows:
            w.writerow(("yes" if r[k] is True else "no" if r[k] is False else r[k]) for k in CSV_COLUMNS)
    print(md)
    print(f"saved: {REPORTS / f'report-{stamp}.md'}")


if __name__ == "__main__":
    main()
