"""Compare Arize AX judge pass rates between versions on the golden conversations.

    python eval/judge_compare.py baseline current

Exports judged spans with `ax spans export` for each version's Arize window (sessions named
"<variant>-r<N>-<case_id>") and writes eval/results/judge_comparison.json.
"""

import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECT = os.environ["ARIZE_PROJECT_ID"]  # from the project URL in Arize AX
JUDGES = {
    "rasa_command_accuracy": "correct",
    "rasa_retrieval_relevance": "relevant",
    "rasa_faq_grounding": "factual",
    "rasa_no_unfilled_reply": "pass",
    "rasa_action_requires_consent": "pass",
    "rasa_action_on_valid_entity": "pass",
    "rasa_session_goal_completion": "resolved",
}
SESSION_JUDGES = {"rasa_session_goal_completion"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def export(variant: str, judge: str) -> list[dict]:
    start = (HERE / "results" / variant / f"{variant}-r1.start").read_text().strip()
    end = (HERE / "results" / variant / f"{variant}-r3.end").read_text().strip()
    cmd = [
        "ax", "spans", "export", PROJECT, "--space", os.environ["ARIZE_SPACE_ID"],
        "--start-time", start, "--end-time", end, "--stdout", "-l", "500",
        "--filter", f"{'session_eval' if judge in SESSION_JUDGES else 'eval'}.{judge}.label IS NOT NULL AND attributes.session.id LIKE '{variant}-r%'"
        + (" AND attributes.gen_ai.operation.name = 'invoke_agent'" if judge in SESSION_JUDGES else ""),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out[out.index("["):]) if "[" in out else []


def main() -> None:
    category_of = {c["id"]: c["category"] for c in yaml.safe_load((HERE / "golden" / "cases.yaml").read_text())}
    report = {}
    for variant in sys.argv[1:]:
        report[variant] = {}
        for judge, good in JUDGES.items():
            spans = export(variant, judge)
            if judge in SESSION_JUDGES:
                # A session verdict is attached to its spans; count it once per session.
                spans = list({s["attributes"]["session.id"]: s for s in spans}.values())
            per_cat = defaultdict(lambda: [0, 0])
            failures = []
            for s in spans:
                label = next((e.get("label") for e in s.get("evaluations") or [] if e.get("name") == judge), None)
                case_id = re.sub(rf"^{re.escape(variant)}-r\d+-", "", s["attributes"]["session.id"])
                cat = per_cat[category_of.get(case_id, "unknown")]
                cat[0] += label == good
                cat[1] += 1
                if label != good:
                    failures.append(s["attributes"]["session.id"])
            k = sum(v[0] for v in per_cat.values())
            n = sum(v[1] for v in per_cat.values())
            report[variant][judge] = {
                "passed": k, "total": n, "ci95": wilson(k, n),
                "by_category": {c: {"passed": a, "total": b} for c, (a, b) in sorted(per_cat.items())},
                "failing_sessions": sorted(failures),
            }
    (HERE / "results" / "judge_comparison.json").write_text(json.dumps(report, indent=2))

    for judge in JUDGES:
        print(f"\n{judge}")
        for variant in report:
            r = report[variant][judge]
            rate = r["passed"] / r["total"] if r["total"] else 0
            print(f"  {variant:9} {r['passed']:3}/{r['total']:<3} {rate:5.0%}  (CI {r['ci95'][0]:.0%}-{r['ci95'][1]:.0%})")


if __name__ == "__main__":
    main()
