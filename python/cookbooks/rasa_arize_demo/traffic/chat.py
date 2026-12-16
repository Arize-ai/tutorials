"""Chat with the Rasa assistant from the terminal through the REST channel."""

import argparse
import os
import uuid

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("RASA_URL", "http://localhost:5005/webhooks/rest/webhook"))
    parser.add_argument("--session", default=f"chat-{uuid.uuid4().hex[:6]}")
    parser.add_argument("--user", default="demo-user")
    args = parser.parse_args()

    print(f"session {args.session} — Ctrl+C to quit")
    while True:
        try:
            text = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        response = requests.post(args.url, json={"sender": args.session, "message": text, "metadata": {"user_id": args.user}}, timeout=120)
        response.raise_for_status()
        for message in response.json():
            if message.get("text"):
                print(f"bot: {message['text']}")


if __name__ == "__main__":
    main()
