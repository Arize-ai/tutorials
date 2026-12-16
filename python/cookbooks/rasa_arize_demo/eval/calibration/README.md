# Judge calibration

50 baseline spans, stratified so each judge's positive and negative verdicts are represented
(`sample.json`, seed 7), were labelled in Arize annotation queues against the same criteria the
judges use. `agreement.py` compares the judge verdicts with those labels (`agreement.json`).

**Labeller:** for this demo the labels in `labels.json` were produced by Claude acting as a stand-in
annotator, not by a person, so the agreement numbers show the method rather than human calibration.
To calibrate against people, label the same spans in your own annotation queue and export the labels
in the same format.

Result: retrieval relevance and grounding agree 10/10. Command accuracy agrees 21/30 (kappa 0.40):
the judge catches 7/8 real failures but raises 8 false alarms, mainly lowercase categorical values,
references kept exactly as typed (which the command-generator prompt requires), and reasonable
judgement calls. Its "incorrect" rate therefore understates command quality.

## Session judge

34 sessions from the final runs (`session_sample.json`: every session the judge marked unresolved in the
improved version, plus samples of the baseline and of resolved sessions) were labelled in a
**session-level** Arize annotation queue ("Rasa calibration: session goal completion", config
`human_goal_completion`). `session_agreement.py` writes `session_agreement.json`.

Result: 22/34 agree (65%, kappa 0.33). The judge catches 12/14 real failures but raises 10 false alarms
out of 20. Four patterns:
- it doesn't know the seat map (A = window): it rewarded the wrong aisle seat and penalized the right window seat;
- it penalizes a correct clarifying question when the test conversation ends before the customer answers;
- it penalizes a correct "I don't know" for a topic the docs don't cover;
- noise: identical transcripts got different verdicts.

The sample over-represents judged failures, so 65% is not a population accuracy. Labels were produced by
Claude standing in for a human annotator.

### Judge v3

`../evaluators/session_goal_v3.txt` adds the seat map, treats a correct next step or a correct "can't do
that" as resolved, and treats promising an unsupported action as unresolved. Re-scored on the same 34
sessions: 31/34 agree (91%, kappa 0.81), 11/14 failures caught, 0/20 false alarms
(`session_agreement_v3.json`). In-sample, because the rules came from these disagreements; confirm on a
fresh labelled set.
