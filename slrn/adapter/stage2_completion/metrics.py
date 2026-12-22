"""Keep the original decision and partition full predictions by answer type."""

import numpy as np

from ..bench import require
from ..stage2_conditional import metrics as prior
from ..stage2_conditional.inputs import LAYOUTS
from .inputs import COLORS, COUNT, START


def aliases(d, rows):
    top = d["top"][rows]
    red, blue = COLORS
    red_count = int((top == red).sum())
    blue_count = int((top == blue).sum())
    matches = int((top[:, :4] == red).sum() + (top[:, 4:] == blue).sum())
    codes = int((top == d["forced"][rows]).sum())
    return {
        "red": red_count,
        "blue": blue_count,
        "match": matches,
        "opposite": red_count + blue_count - matches,
        "codes": codes,
        "remaining": top.size - red_count - blue_count - codes,
    }


def summarize(d, start, tokens):
    require(not np.isin(tokens, COLORS).any(), "alias used as code")
    result = prior.summarize(d, start, tokens)
    result["aliases"] = aliases(d, slice(None))
    result["by_presentation"] = {}
    for c, cue in enumerate(LAYOUTS):
        mask = d["index"] // 4 % 4 == c
        result["by_presentation"][cue] = {
            **prior.counts(d, mask),
            "aliases": aliases(d, mask),
        }
        for w, write in enumerate(LAYOUTS):
            rows = mask & (d["index"] % 4 == w)
            result["by_layout"][write + "_" + cue]["aliases"] = aliases(d, rows)
    return result


def recount(first, second, manifest):
    screen = summarize(first, START, prior.candidates(manifest["screen"]))
    require((second is not None) == screen["passed"], "validation boundary drift")
    validation = None
    outcome = "screen_miss"
    if screen["passed"]:
        validation = summarize(second, START + COUNT, prior.candidates(manifest["validation"]))
        outcome = "completion_pass" if validation["passed"] else "validation_miss"
    return {
        "decision": "stop_for_review",
        "interpretation": outcome,
        "screen": screen,
        "validation": validation,
        "passed": outcome == "completion_pass",
        "end_explicit_1_5b_on_miss": outcome != "completion_pass",
    }
