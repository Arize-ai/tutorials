"""Summarize Rasa e2e pass rates per category across runs, with Wilson 95% intervals.

    python eval/summarize.py baseline [improved ...]

Reads eval/results/<variant>/<variant>-r<N>/e2e_results_{passed,failed}.yml and writes
eval/results/<variant>/summary.json.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def test_names(path: Path) -> list[str]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or []
    items = data if isinstance(data, list) else data.get("test_results", [])
    return [item.get("name") for item in items]


def summarize(variant: str) -> dict:
    cases = yaml.safe_load((HERE / "golden" / "cases.yaml").read_text())
    category_of = {c["id"]: c["category"] for c in cases}
    per_case = defaultdict(lambda: [0, 0])
    runs = sorted(p for p in (HERE / "results" / variant).glob(f"{variant}-r*") if p.is_dir())
    for run in runs:
        for name in test_names(run / "e2e_results_passed.yml"):
            per_case[name][0] += 1
            per_case[name][1] += 1
        for name in test_names(run / "e2e_results_failed.yml"):
            per_case[name][1] += 1

    per_category = defaultdict(lambda: [0, 0])
    for case_id, (passed, total) in per_case.items():
        per_category[category_of[case_id]][0] += passed
        per_category[category_of[case_id]][1] += total
    passed_all = sum(p for p, _ in per_category.values())
    total_all = sum(t for _, t in per_category.values())

    summary = {
        "variant": variant,
        "runs": len(runs),
        "overall": {"passed": passed_all, "total": total_all, "ci95": wilson(passed_all, total_all)},
        "categories": {
            cat: {"passed": p, "total": t, "ci95": wilson(p, t)} for cat, (p, t) in sorted(per_category.items())
        },
        "unstable_or_failing_cases": {
            case_id: f"{p}/{t}" for case_id, (p, t) in sorted(per_case.items()) if p < t
        },
    }
    (HERE / "results" / variant / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    for variant in sys.argv[1:] or ["baseline"]:
        s = summarize(variant)
        o = s["overall"]
        print(f"\n{variant}: {s['runs']} runs | overall {o['passed']}/{o['total']} = {o['passed'] / o['total']:.0%} (95% CI {o['ci95'][0]:.0%}-{o['ci95'][1]:.0%})")
        for cat, c in s["categories"].items():
            print(f"  {cat:26} {c['passed']:3}/{c['total']:<3} {c['passed'] / c['total']:5.0%}  (CI {c['ci95'][0]:.0%}-{c['ci95'][1]:.0%})")
        print("  failing or unstable:", s["unstable_or_failing_cases"])


if __name__ == "__main__":
    main()
