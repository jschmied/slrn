"""Reuse the frozen #84 gates and #85 alias diagnostics on fresh 3B indices."""

from ..bench import require
from ..stage2_completion.metrics import summarize
from ..stage2_conditional.metrics import candidates
from .inputs import COUNT, START


def recount(first, second, manifest):
    screen = summarize(first, START, candidates(manifest["screen"]))
    require((second is not None) == screen["passed"], "validation boundary drift")
    validation = None
    outcome = "screen_miss"
    if screen["passed"]:
        validation = summarize(second, START + COUNT, candidates(manifest["validation"]))
        outcome = "text_pass" if validation["passed"] else "validation_miss"
    return {
        "decision": "stop_for_review",
        "interpretation": outcome,
        "screen": screen,
        "validation": validation,
        "passed": outcome == "text_pass",
    }
