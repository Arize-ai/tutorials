import re

from arize.experimental.datasets.experiments.evaluators.base import CodeEvaluator, EvaluationResult

UNFILLED = re.compile(r"\bNone\b|\bnull\b|\{[A-Za-z_]+\}")


class NoUnfilledReply(CodeEvaluator):
    """A customer-facing reply must never contain an unfilled value such as "None" or "{slot}"."""

    def evaluate(self, *, output=None, **kwargs) -> EvaluationResult:
        match = UNFILLED.search(str(output or ""))
        if match:
            return EvaluationResult(score=0, label="fail", explanation=f"Reply contains unfilled value {match.group(0)!r}")
        return EvaluationResult(score=1, label="pass", explanation="No unfilled values in the reply")
