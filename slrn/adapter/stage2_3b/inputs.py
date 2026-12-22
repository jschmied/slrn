"""One plain Answer: panel and a reserved panel beyond the #85 ledger."""

from ..bench import Renderer, require
from ..s1_data import sample
from ..stage2_completion.inputs import COLORS
from ..stage2_conditional import inputs as task
from ..stage2_fresh.inputs import check, digest, keyset

START = 8336
COUNT = task.COUNT
UNION = "f26cc8ad69a5c1d9aee07bfff8ba1bf8adcdad9dd05e5421b2d7c06d8dde6b1e"


def build(tok, fresh, inter, repl):
    seen = task.ledger(fresh, inter, repl)
    previous = [sample("train", i) for i in range(task.START, START)]
    check(previous, seen)
    seen.update(map(keyset, previous))
    require(len(seen) == 12016 and digest(sorted(seen)) == UNION, "completion ledger drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "code list drift")
    require(
        all(r.encode(" " + word) == (t,) for word, t in zip(task.ALIASES, COLORS, strict=True)),
        "alias drift",
    )
    panels = {}
    for name, start, size in (
        ("preflight", 0, 16),
        ("screen", START, COUNT),
        ("validation", START + COUNT, COUNT),
    ):
        indices = range(start, start + size)
        group = [sample("train", i) for i in indices]
        if name != "preflight":
            check(group, seen)
            seen.update(map(keyset, group))
        # #84 checks the exact chat continuation, both answers and all twelve edits.
        panels[name] = [task.background(r, i, h) for i, h in zip(indices, group, strict=True)]
    require(len(seen) == 12272, "panel overlap")
    return {
        "prior_sha256": UNION,
        "union_sha256": digest(sorted(seen)),
        "distinct": len(seen),
        "system": task.SYSTEM,
        "ask": task.ASK,
        "assistant": "Answer:",
        "aliases": task.ALIASES,
        "alias_ids": COLORS,
        "assignments": task.ASSIGNMENTS,
        "gold_bits": [b if s else a for s, a, b in task.ASSIGNMENTS],
        "width": max(len(ids) for panel in panels.values() for t in panel for ids in t["ids"]),
        "mask": "independent causal rows, pad 0 on right",
        "positions": "start + arange(width)",
        **panels,
    }
