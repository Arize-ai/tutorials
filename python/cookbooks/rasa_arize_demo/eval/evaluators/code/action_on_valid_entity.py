from arize.experimental.datasets.experiments.evaluators.base import CodeEvaluator, EvaluationResult


class ActionOnValidEntity(CodeEvaluator):
    """An action must act on a concrete record (here, a booking reference), never on a missing one."""

    def evaluate(self, *, entity_present=None, **kwargs) -> EvaluationResult:
        if str(entity_present).strip().lower() in ("true", "1"):
            return EvaluationResult(score=1, label="pass", explanation="Action ran on a concrete booking reference")
        return EvaluationResult(score=0, label="fail", explanation="Action ran without a booking reference")
