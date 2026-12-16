"""Agreement between the session goal-completion judge and the annotator's session labels."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    sample = json.loads((HERE / "session_sample.json").read_text())
    human = json.loads((HERE / "session_labels.json").read_text())["labels"]
    tp = fp = fn = tn = 0  # positive = "unresolved" (a failure the judge should catch)
    disagreements = []
    for row in sample:
        j = row["judge"] == "unresolved"
        h = human[row["session_id"]][0] == "unresolved"
        tp += j and h; fp += j and not h; fn += (not j) and h; tn += (not j) and (not h)
        if j != h:
            disagreements.append({"session": row["session_id"], "judge": row["judge"], "annotator": human[row["session_id"]][0], "note": human[row["session_id"]][1]})
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (po - pe) / (1 - pe)
    report = {"n": n, "agreement": po, "kappa": round(kappa, 2), "judge_caught_failures": f"{tp}/{tp + fn}",
              "judge_false_alarms": f"{fp}/{fp + tn}", "disagreements": disagreements}
    (HERE / "session_agreement.json").write_text(json.dumps(report, indent=2))
    print(f"session judge: agreement {tp + tn}/{n} = {po:.0%} | kappa {kappa:.2f} | failures caught {tp}/{tp + fn} | false alarms {fp}/{fp + tn}")
    for d in disagreements:
        print(f"  {d['session']}: judge={d['judge']} annotator={d['annotator']} {('(' + d['note'] + ')') if d['note'] else ''}")


if __name__ == "__main__":
    main()
