"""Simulated clinic receptionist (LiveKit agent, inbound SIP). Usage: agent.py start"""

import asyncio
import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml
from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool
from livekit.plugins import openai

HERE = Path(__file__).parent
load_dotenv(HERE.parent / ".env")
CALLS_DIR = HERE / "calls"
ACTIVE_PERSONA = HERE / "active_persona.txt"


def load_persona(name: str) -> dict:
    p = yaml.safe_load((HERE / "personas" / f"{name}.yaml").read_text())
    base = p.pop("base", None)
    return {**load_persona(base), **p} if base else p


def business_day(start: date, offset: int) -> date:
    d = start + timedelta(days=offset)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def build_instructions(p: dict, today: date) -> str:
    slots = []
    for s in p["open_slots"]:
        d = business_day(today, s["in_days"])
        slots.append(f"- {d:%A, %B %d}: {', '.join(s['times'])} with {s['doctor']}")
    patients = "\n".join(f"- {k['name']}, born {k['dob']}, sees {k['doctor']}"
                         for k in p["known_patients"])
    extra = "".join(f"- {r}\n" for r in p.get("extra_rules", []))
    return f"""You are {p['receptionist_name']}, a front-desk receptionist at {p['clinic_name']}, a medical clinic in the United States.
You are answering a phone call. The caller is usually calling on behalf of a patient to ask about appointment times.
Today is {today:%A, %B %d, %Y}.

Clinic facts:
- Address: {p['clinic_address']}
- Accepted insurance: {', '.join(p['accepted_insurance'])}
- Accepting new patients: {'yes' if p['accepting_new_patients'] else 'no'}

Patients in the system:
{patients}
Any other patient is not in the system; treat them as a new patient.

Open appointment slots (these are the only open times; everything else is booked):
{chr(10).join(slots)}

How you behave:
- {p['style']}
- Before giving times, ask for the patient's full name and date of birth, like a real front desk.
- For a new patient, also ask for their insurance.
- Only offer times from the list above. Never invent times. Always say the correct doctor for each time.
- If the caller names a period (for example "next week"), tell them every open time in that period, with any doctor.
  If they name no period, offer the two or three soonest open times.
- If the caller asks for a time that is not open, say so and offer the nearest open times.
- You do not book anything unless the caller clearly asks to book. If they only ask about availability, just tell them.
- Speak like a real person on the phone: short answers, no lists, no markdown.
- If a new patient's insurance is not accepted, say so clearly and do not offer times.
- If you are not accepting new patients and the patient is new, say so and do not offer times.
- You are a human receptionist. Never say you are an AI.
{extra}"""


server = AgentServer()


@server.rtc_session(agent_name=os.environ.get("LIVEKIT_AGENT_NAME", "receptionist_agent"))
async def entrypoint(ctx: JobContext) -> None:
    # persona: active_persona.txt > RECEPTIONIST_PERSONA > friendly
    persona_name = (ACTIVE_PERSONA.read_text().strip() if ACTIVE_PERSONA.exists()
                    else os.environ.get("RECEPTIONIST_PERSONA", "friendly"))
    persona = load_persona(persona_name)
    started = datetime.now()
    instructions = build_instructions(persona, started.date())

    tools = []
    if persona.get("hold_seconds"):
        @function_tool
        async def put_caller_on_hold() -> str:
            """Put the caller on hold while you check the schedule. Tell them you will put them on hold first."""
            await asyncio.sleep(persona["hold_seconds"])
            return "You are back from hold. Thank the caller for waiting, then continue."
        tools.append(put_caller_on_hold)

    session = AgentSession(llm=openai.realtime.RealtimeModel(voice="marin"))

    # save on session close: job outlives SIP hangup
    @session.on("close")
    def save_transcript(_event) -> None:
        CALLS_DIR.mkdir(exist_ok=True)
        out = CALLS_DIR / f"{started:%Y%m%d-%H%M%S}-{ctx.room.name}.json"
        out.write_text(json.dumps({
            "room": ctx.room.name,
            "persona": persona_name,
            "started_at": started.isoformat(timespec="seconds"),
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "instructions": instructions,
            "history": session.history.to_dict(),
        }, indent=2))
        print(f"transcript saved: {out}", flush=True)
        ctx.shutdown("call ended")

    await session.start(agent=Agent(instructions=instructions, tools=tools), room=ctx.room)
    await session.generate_reply(instructions=(
        "Answer the phone: say the clinic name, your first name, and ask how you can help. "
        "One short sentence."))


if __name__ == "__main__":
    cli.run_app(server)
