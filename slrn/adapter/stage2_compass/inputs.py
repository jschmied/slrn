"""One new compass grid per model, excluding all earlier key sets."""

from random import Random

from ..bench import GAP, Renderer, _draw, require
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_task_search import inputs as ts
from ..stage2_value_position.inputs import exclusions, grow

PRIOR = "8258f3a81fa48f55a430f68aca4e1b7a2d4f40495fbcacdb73449a9417ec796f"
STOP = (151645, 151643)
LIMIT_IDS = 6


def build(tok, fresh, inter, repl, old):
    seen = exclusions(fresh, inter, repl)
    for i in range(256):
        short = _draw(16, i, "dev", Random(f"slrn-s2/104/dev/{i}"))
        mid = grow(short, 32, i)
        seen.update(keyset(h) for h in (short, mid, grow(mid, 64, i)))
    require(len(seen) == 13808 and digest(sorted(seen)) == ts.PRIOR, "vp1 union drift")
    prompts = set()
    for panel in old["panels"]:
        for case in panel["cases"]:
            seen.add(tuple(sorted(map(tuple, case["keys"]))))
            prompts.update(row["text"] for row in case["rows"])
    require(
        len(seen) == 14192
        and digest(sorted(seen)) == old["union"] == PRIOR
        and len(prompts) == 4992,
        "ts1 union drift",
    )
    r = Renderer(tok)
    require(
        (tok.eos_token_id, tok.pad_token_id) == STOP
        and digest(r.values) == repl["values_sha256"]
        and GAP == 512,
        "tokenizer drift",
    )
    pins = (10200, 9806, 10984, 9710, 40829, 52242, 41452, 52985)
    words = (*ts.VERTICAL, *ts.HORIZONTAL, *ts.DIAGONALS)
    require(
        all(r.encode(" " + w) == (t,) for w, t in zip(words, pins, strict=True)), "direction drift"
    )
    panels = []
    for p, size in enumerate(("1.5", "3")):
        cases = []
        for i in range(96):
            h = _draw(16, i, "dev", Random(f"slrn-s2/108/dev/{p}/{i}"))
            require(keyset(h) not in seen, "background overlap")
            seen.add(keyset(h))
            c = ts.background(r, 2 * p + 1, i, h)
            for row in c["rows"]:
                require(row["text"] not in prompts, "repeated prompt")
                prompts.add(row["text"])
            cases.append(c)
        width = max(len(row["ids"]) for c in cases for row in c["rows"])
        panels.append(
            {"panel": p, "model": size, "task": "compass", "width": width, "cases": cases}
        )
    require(len(seen) == 14384 and len(prompts) == 6528, "incomplete ledger")
    return {
        "panels": panels,
        "prior": PRIOR,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "mask": "independent causal rows, right pad 0 to panel width + step",
        "stop_ids": STOP,
        "limit": LIMIT_IDS,
    }
