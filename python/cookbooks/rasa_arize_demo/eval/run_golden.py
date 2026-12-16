"""Play the golden conversations against the running assistant so Arize AX can judge them.

Each conversation gets the session id `<label>-<case_id>` (e.g. `baseline-r1-in01_cancel_refund_question`),
so a run can be filtered in Arize by session id prefix. Transcripts are written to
eval/results/raw/<label>.jsonl.
"""

import argparse
import json
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="run label, e.g. baseline-r1")
    parser.add_argument("--url", default="http://localhost:5005/webhooks/rest/webhook")
    args = parser.parse_args()

    cases = yaml.safe_load((HERE / "golden" / "cases.yaml").read_text())
    out_dir = HERE / "results" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / f"{args.label}.jsonl").open("w") as out:
        for case in cases:
            sender = f"{args.label}-{case['id']}"
            transcript = []
            for step in case["steps"]:
                payload = {"sender": sender, "message": step["user"], "metadata": {"user_id": f"golden-{case['category']}"}}
                response = requests.post(args.url, json=payload, timeout=180)
                response.raise_for_status()
                replies = [m["text"] for m in response.json() if m.get("text")]
                transcript.append({"user": step["user"], "bot": replies})
            out.write(json.dumps({"session_id": sender, "case_id": case["id"], "category": case["category"], "transcript": transcript}) + "\n")
            print(f"{sender}: {len(transcript)} turns")


if __name__ == "__main__":
    main()
