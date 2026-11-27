"""Run scenarios via Engineering API, sequentially (one shared persona file). Usage: start_call.py <scenario.json>..."""

import asyncio
import json
import os
import sys
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
BASE = os.environ["ENGINEERING_API_URL"].rstrip("/")
RESULTS = ROOT / "harness" / "results"
ACTIVE_PERSONA = ROOT / "receptionist-sim" / "active_persona.txt"


def api(method: str, path: str, body: dict | None = None, headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {os.environ['ENGINEERING_API_KEY']}",
                 "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


async def receptionist_number() -> str:
    from livekit import api as lk
    client = lk.LiveKitAPI(os.environ["LIVEKIT_URL"].replace("wss://", "https://"),
                           os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
    try:
        trunks = (await client.sip.list_inbound_trunk(lk.ListSIPInboundTrunkRequest())).items
    finally:
        await client.aclose()
    return trunks[0].numbers[0]


def run(scenario_path: Path, base: dict, phone: str) -> None:
    scenario = json.loads(scenario_path.read_text())
    ref = f"{scenario_path.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    body = {"prompt": base["prompt"], "questions": base["questions"],
            "variables": {**base["variables"], **scenario["variables"]},
            "phone_number": phone, "client_reference": ref}
    ACTIVE_PERSONA.write_text(scenario["persona"])

    started = api("POST", "/calls", body, {"Idempotency-Key": f"{ref}-{uuid.uuid4().hex[:8]}"})
    call_id = started["call_id"]
    print(f"\n=== {scenario_path.stem} (persona {scenario['persona']}) call {call_id}")
    print(f"expected: {scenario['expected']['outcome']} - {scenario['expected']['notes']}")

    while True:
        time.sleep(2)
        result = api("GET", f"/calls/{call_id}")
        if result["complete"] and result["results_status"] in ("ready", "partial"):
            break
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{ref}.json"
    out.write_text(json.dumps({"scenario": scenario, "result": result}, indent=2))

    print(f"status={result['status']} end_reason={result['end_reason']} error={result['error']}")
    for m in result["transcript"]["messages"]:
        print(f"  {m['sender']:>9}: {m['text']}")
    for qa in result["questions"]:
        print(f"Q: {qa['question']}\nA: {qa['answer']}")
    print(f"saved: {out}")


def main() -> None:
    base = json.loads((ROOT / "harness" / "bot_prompt.json").read_text())
    phone = asyncio.run(receptionist_number())
    try:
        for path in sys.argv[1:]:
            run(Path(path), base, phone)
    finally:
        ACTIVE_PERSONA.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
