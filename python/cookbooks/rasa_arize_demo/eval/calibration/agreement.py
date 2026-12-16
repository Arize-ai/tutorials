"""Agreement between the LLM judges and the annotator labels in eval/calibration/labels.json."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEGATIVE = {"rasa_command_accuracy": "incorrect", "rasa_faq_grounding": "hallucinated", "rasa_retrieval_relevance": "unrelated"}


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    sample = json.loads((HERE / "sample.json").read_text())
    human = json.loads((HERE / "labels.json").read_text())["labels"]
    report = {}
    for ev, rows in sample.items():
        neg = NEGATIVE[ev]
        tp = fp = fn = tn = 0  # positive class = "failure" (the thing the judge should catch)
        disagreements = []
        for r in rows:
            j = r["judge_label"] == neg
            h = human[r["span_id"]][1] == neg
            tp += j and h; fp += j and not h; fn += (not j) and h; tn += (not j) and (not h)
            if j != h:
                disagreements.append({"session": r["session_id"], "judge": r["judge_label"], "human": human[r["span_id"]][1]})
        n = len(rows)
        report[ev] = {
            "n": n, "agreement": (tp + tn) / n,
            "judge_caught_failures": f"{tp}/{tp + fn}" if tp + fn else "n/a (annotator found no failures)",
            "judge_false_alarms": f"{fp}/{fp + tn}",
            "cohen_kappa": round(kappa(tp, fp, fn, tn), 2) if (tp + fn) and (fp + tn) else None,
            "disagreements": disagreements,
        }
        print(f"{ev}: agreement {tp + tn}/{n} = {(tp + tn) / n:.0%} | failures caught {report[ev]['judge_caught_failures']} | false alarms {report[ev]['judge_false_alarms']} | kappa {report[ev]['cohen_kappa']}")
        for d in disagreements:
            print(f"    disagree: {d['session']}: judge={d['judge']} annotator={d['human']}")
    (HERE / "agreement.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
