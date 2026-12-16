"""Compile eval/golden/cases.yaml into Rasa e2e test files and an Arize dataset file."""

import json
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"


def main() -> None:
    cases = yaml.safe_load((GOLDEN / "cases.yaml").read_text())
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case ids in cases.yaml")

    by_category = defaultdict(list)
    for case in cases:
        by_category[case["category"]].append({"test_case": case["id"], "steps": case["steps"]})

    e2e_dir = GOLDEN / "e2e"
    e2e_dir.mkdir(exist_ok=True)
    for old in e2e_dir.glob("*.yml"):
        old.unlink()
    for category, test_cases in sorted(by_category.items()):
        header = "# Generated from eval/golden/cases.yaml by eval/build_golden.py. Do not edit.\n"
        body = yaml.safe_dump({"test_cases": test_cases}, sort_keys=False, allow_unicode=True)
        (e2e_dir / f"golden_{category}.yml").write_text(header + body)

    with (GOLDEN / "dataset.jsonl").open("w") as out:
        for case in cases:
            turns = [step["user"] for step in case["steps"]]
            out.write(json.dumps({
                "case_id": case["id"],
                "category": case["category"],
                "answerable": case.get("answerable"),
                "user_turns": json.dumps(turns),
                "first_user_message": turns[0],
                "expected_outcome": case["expected_outcome"],
            }) + "\n")

    counts = {k: len(v) for k, v in sorted(by_category.items())}
    print(f"{len(cases)} cases -> {len(counts)} e2e files and dataset.jsonl: {counts}")


if __name__ == "__main__":
    main()
