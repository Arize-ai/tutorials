"""Send scripted and LLM-simulated conversations to the Rasa REST channel.

Each conversation uses a fresh sender_id, which Rasa reports as the session id,
so every conversation shows up as one session in Arize AX.
"""

import argparse
import os
import random
import uuid
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).resolve().parent

PERSONAS = [
    "You are a busy traveller with booking ABC123 who wants to know if the flight is on time and which gate it leaves from.",
    "You have booking XYZ789 and want to cancel it, but first you want to understand whether you get cash or credit back.",
    "You have booking LMN456 (a Basic fare) and insist on choosing a window seat.",
    "You are travelling with a 12 kg dog and want to know if it can come in the cabin with you.",
    "You are annoyed because your flight XYZ789 is delayed and you want to know your options, including a refund.",
    "You want to change your seat but you initially give the wrong booking reference (ABC124) before correcting it to ABC123.",
]


def send(url: str, sender_id: str, text: str, user_id: str) -> list[str]:
    payload = {"sender": sender_id, "message": text, "metadata": {"user_id": user_id}}
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    return [m["text"] for m in response.json() if m.get("text")]


def run_scripted(url: str, scenarios: list[dict]) -> None:
    for index, scenario in enumerate(scenarios):
        sender_id = f"{scenario['name']}-{uuid.uuid4().hex[:6]}"
        user_id = f"customer-{index % 5:03d}"
        print(f"\n=== {scenario['name']}  (session {sender_id})")
        for turn in scenario["turns"]:
            print(f"  user: {turn}")
            for reply in send(url, sender_id, turn, user_id):
                print(f"  bot:  {reply}")


def run_personas(url: str, count: int, max_turns: int, model: str) -> None:
    client = OpenAI()
    for i in range(count):
        persona = random.choice(PERSONAS)
        sender_id = f"persona-{i}-{uuid.uuid4().hex[:6]}"
        user_id = f"persona-customer-{i:03d}"
        print(f"\n=== persona {i}  (session {sender_id})\n  goal: {persona}")
        transcript: list[str] = []
        for _ in range(max_turns):
            user_text = client.responses.create(
                model=model,
                instructions=(
                    f"{persona}\nYou are chatting with Acme Air's support assistant. "
                    "Write only your next short message as the customer. "
                    "If your goal is achieved or clearly cannot be achieved, reply with exactly DONE."
                ),
                input="\n".join(transcript) or "(conversation has not started)",
            ).output_text.strip()
            if user_text == "DONE":
                break
            print(f"  user: {user_text}")
            transcript.append(f"customer: {user_text}")
            for reply in send(url, sender_id, user_text, user_id):
                print(f"  bot:  {reply}")
                transcript.append(f"assistant: {reply}")


def main() -> None:
    load_dotenv(HERE.parent / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("RASA_URL", "http://localhost:5005/webhooks/rest/webhook"))
    parser.add_argument("--scenarios", type=Path, default=HERE / "scenarios.yaml")
    parser.add_argument("--only", help="Run only the scripted scenario with this name")
    parser.add_argument("--personas", type=int, default=0, help="Number of LLM-simulated conversations to run")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--skip-scripted", action="store_true")
    args = parser.parse_args()

    if not args.skip_scripted:
        scenarios = yaml.safe_load(args.scenarios.read_text())
        if args.only:
            scenarios = [s for s in scenarios if s["name"] == args.only]
        run_scripted(args.url, scenarios)
    if args.personas:
        run_personas(args.url, args.personas, args.max_turns, args.model)


if __name__ == "__main__":
    main()
