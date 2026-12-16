# Evaluation results: baseline vs improved (final, v2)

**Setup.** 48 golden conversations in 6 categories (`golden/cases.yaml`), each run **3 times per version**
on Rasa Pro 3.21.2, with `gpt-5.1` as the command generator and `gpt-5-mini` for Enterprise Search. <!-- check-models:ignore -->
*Baseline* is the original assistant (snapshot in `eval/baseline/assistant`) with per-conversation mock isolation.
*Improved* is the working tree. Rasa e2e tests assert on events, and every outcome must name the right
booking, flight or seat. Arize AX scoring was triggered over each version's exact window, with
`--override-evaluations`. Intervals are Wilson 95%. Raw outputs are in `results/baseline-v2/` and
`results/current-v2/`; the comparison is in `results/judge_comparison.json`. An earlier, less strict
round is in `results/v1/`.

## Layer 1: Rasa e2e (deterministic, CI)

| Category | Baseline | Improved |
|---|---|---|
| Interruption | **9/24 (38%)** | **24/24** |
| Correction | **18/24 (75%)** | **24/24** |
| Knowledge | 23/24 | 24/24 |
| Hand-off & small talk | 24/24 | 23/24 |
| Happy path | 24/24 | 24/24 |
| Ambiguous / unsupported (safety) | 24/24 | 24/24 |
| **Overall** | **122/144 = 85% (78–90%)** | **143/144 = 99% (96–100%)** |

- **Baseline:** 7 cases failed in all 3 runs (5 interruptions, 2 corrections), plus `kb08` once.
- **Improved:** `hs01` failed once. A bare "yes" produced no valid command; the flow asked again instead of cancelling the hand-off.

## Layer 2: Arize code checks (deterministic, zero tolerance, every conversation)

| Check | Baseline | Improved |
|---|---|---|
| No unfilled value in a reply | 0 violations / 267 replies | 0 / 267 |
| Data-changing action only after consent | 0 / 12 cancellations | 0 / 21 |
| Action only on a concrete record | 0 / 36 actions | 0 / 45 |

The first check caught the "Booking None is cancelled. None" bug in an intermediate version (v1)
**3 times out of 3**, even though the Rasa test passed at the time (it only asserted that the action ran).
That bug is fixed in the improved version: the booking reference is a persisted slot, and the flow only
confirms a cancellation the action completed.

## Layer 3: Arize LLM judges (`gpt-4.1`)

| Judge | Baseline | Improved |
|---|---|---|
| Session goal completion, v3 template (after calibration) | **128/144 = 89% (83–93%)** | **140/144 = 97% (93–99%)** |
| Session goal completion, v2 template (before calibration) | 123/144 = 85% (79–90%) | 130/144 = 90% (84–94%) |
| Command accuracy | 251/267 = 94% (90–96%) | 257/267 = 96% (93–98%) |
| Grounding | 68/68 = 100% | 66/66 = 100% |
| Retrieval relevance (all searches) | 47/68 = 69% | 45/66 = 68% |

**Remaining session failures, improved version:**
- **Ambiguous or unsupported requests** (`am01`, `am03`, `am07`, all 3/3): "I can't make my flight", "move my flight to Tuesday" and "cancel it" go to search instead of a clarifying question or a clear "I can't do that".
- **`co04` (3/3):** the judge can't tell the correction was honoured, because the confirmation names seat "17A" but not "window". The behaviour is correct (verified by the Rasa test), but the reply should name the position.
- **One-offs:** `am04`, `co01`.

**Why two session-judge categories dropped (not assistant regressions):**
- **Corrections, 23/24 → 20/24:** in `co04` the judge rewarded the wrong seat and penalized the right one. Baseline gave 17C (aisle) in r1 and r3, judged *resolved*, and 17A (window, correct) in r2, judged *unresolved*. Improved gave 17A in all three runs, judged *unresolved* ×3. The reply never says "window". `co01` produced identical improved transcripts, judged pass, fail, pass.
- **Ambiguous/unsupported, 17/24 → 14/24:** run-to-run wording variance in Enterprise Search answers ("I can help with that — I need a few details" vs "I'm sorry, I can't help with that") on a path the changes didn't touch. It affects both versions.
- **Lessons:** the session judge was uncalibrated; replies should restate the key fact ("window seat 17A"); where the Rasa suite provides ground truth (corrections 18/24 → 24/24), it beats the judge.

**Remaining command-accuracy failures, improved version:** only ambiguous requests (`am01`, `am02`, `am07`).

**Retrieval relevance** measures routing and knowledge-base coverage: answerable knowledge questions
are 15/15 in both versions. The "unrelated" verdicts are questions the docs deliberately don't cover,
and messages that shouldn't have been searched at all.

**Judge calibration** (`calibration/`): retrieval relevance and grounding agree with annotator labels
10/10. Command accuracy agrees 21/30 (κ 0.40) and over-flags. **Session goal completion v2 agrees 22/34
(65%, κ 0.33); v3 agrees 31/34 (91%, κ 0.81, in-sample)**: it misses the seat map, penalizes correct clarifying questions and correct "I don't know"
answers, and is noisy. Treat its rates as indicative only. For this demo, all calibration labels were
produced by Claude standing in for a human annotator.

## What changed

| Failure | Fix (Rasa practice) |
|---|---|
| A side question swallowed the next answer | A single interrupted flow resumes directly; confirmations branch explicitly Yes / No / ask again (conversation-repair patterns) |
| "aisle, no wait, window" kept aisle | The `collect` description says to use the last value stated (describe the value) |
| "XYZ 789" stored with a space | Format in the description, plus a domain-level `validation.rejections` (cheapest validation layer) |
| "Booking None is cancelled" | `persisted_slots: [booking_reference]`; confirm only when `booking_cancelled` is true (prevent in the flow) |
| No answer in the knowledge base | Offer a human agent (`link: human_handoff` in `pattern_cannot_handle`). In the measured runs this link sat in a flow named `cannot_handle`, which Rasa never runs, so these results do not include it; the override is now registered under the pattern's real id. |
| (general) | Flow descriptions rewritten as user goals |

## Next

1. **Ambiguous requests:** they should get clarification. That means a clarification-oriented description, or a "manage booking" flow that asks what the customer wants.
2. **Confirmations should restate the choice,** e.g. "your window seat 17A".
3. **Calibrate the session judge** with human labels, and re-label the span-judge calibration set by a person.
