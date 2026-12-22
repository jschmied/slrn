"""Reconstruct complete replies, with separate word and abbreviation counts."""

from collections import Counter

import numpy as np

from ..bench import require
from ..stage2_task_search.inputs import DIAGONALS
from ..stage2_task_search.metrics import gates
from ..stage2_task_search.metrics import recount as first_recount
from .inputs import LIMIT_IDS, STOP

SPACE = " \t\n\r\v\f"
ABBR = ("ne", "nw", "se", "sw")


def decode_row(tok, ids, target, on_list):
    require(0 < len(ids) <= LIMIT_IDS and not set(ids[:-1]).intersection(STOP), "embedded stop")
    ended = ids[-1] in STOP
    require(ended or len(ids) == LIMIT_IDS, "short unterminated row")
    reason = "chat_end" if ids[-1] == STOP[0] else "text_end" if ended else "cap"

    def text(seq):
        return tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    raw = text(ids[:-1] if ended else ids)
    first = text(ids[:1])
    # The model vocabulary is padded beyond the tokenizer. A decoder can
    # silently drop an unmapped ID, leaving an apparently correct answer.
    unmapped = any(k >= len(tok) for k in ids)
    clean = raw.strip(SPACE)
    word = DIAGONALS[target]
    prefix = bool(first) and len(first) < len(word) + 1 and (" " + word).startswith(first)
    return {
        "raw": raw,
        "first": first,
        "reason": reason,
        "group": "on_list" if on_list else "prefix" if prefix else "other_off_list",
        "unmapped": unmapped,
        "word": ended and not unmapped and clean == word,
        "abbr": ended and not unmapped and clean.isascii() and clean.lower() == ABBR[target],
        "extra": ended and clean.startswith(word) and clean != word,
    }


def validate(x):
    ids = x["generated"]
    length = x["length"]
    require(
        ids.shape == (768, LIMIT_IDS)
        and length.shape == (768,)
        and ((length >= 1) & (length <= LIMIT_IDS)).all(),
        "length drift",
    )
    active = np.arange(LIMIT_IDS)[None, :] < length[:, None]
    rival = x["second_id"]
    best = x["maximum"]
    other = x["second"]
    ties = x["tie_count"]
    require(
        ((ids >= 0) == active).all()
        and (ids[~active] == -1).all()
        and (rival[~active] == -1).all()
        and (ties[~active] == 0).all()
        and (best[~active] == 0).all()
        and (other[~active] == 0).all()
        and (ids[active] < 151936).all()
        and (rival[active] >= 0).all()
        and (rival[active] < 151936).all()
        and (ids[active] != rival[active]).all()
        and (best[active] >= other[active]).all()
        and (ties[active] >= 1).all()
        and np.array_equal(ties[active] > 1, best[active] == other[active])
        and (ids[ties > 1] < rival[ties > 1]).all(),
        "invalid greedy trace",
    )
    won = ids[:, 0] == x["gold"]
    require(
        np.array_equal(ids[:, 0], x["top"])
        and np.array_equal(best[:, 0], x["top_logit"])
        and np.array_equal(ties[:, 0], x["ties"])
        and np.array_equal(rival[won, 0], x["other_id"][won])
        and np.array_equal(other[won, 0], x["other"][won]),
        "first step drift",
    )


def summarize(items):
    return {
        "total": len(items),
        "word": sum(x["word"] for x in items),
        "abbr": sum(x["abbr"] for x in items),
        **{k: sum(x["reason"] == k for x in items) for k in ("chat_end", "text_end", "cap")},
    }


def measure(hit, classes):
    grid = hit.reshape(96, 2, 2, 2)
    result = gates(grid, classes, 2)
    a, b = grid[:, 0], grid[:, 1]
    result.update(gains=int((~a & b).sum()), losses=int((a & ~b).sum()))
    return result


def recount(panel, x, tok):
    first = first_recount(panel, x)
    validate(x)
    targets = 2 * x["a"] + x["b"]
    rows = []
    for j, k in enumerate(targets):
        ids = x["generated"][j, : x["length"][j]].tolist()
        decoded = decode_row(tok, ids, k, x["top"][j] in x["choices"][j])
        rows.append(
            {
                "index": int(x["index"][j]),
                "layout": int(x["layout"][j]),
                "target": DIAGONALS[k],
                "ids": ids,
                **decoded,
            }
        )
    classes = targets.reshape(96, 2, 2, 2)[:, 0]
    word = np.array([v["word"] for v in rows])
    abbrev = np.array([v["abbr"] for v in rows])
    full = x["top"] == x["gold"]
    forced = x["forced"] == x["gold"]
    groups = {
        k: summarize([v for v in rows if v["group"] == k])
        for k in ("on_list", "prefix", "other_off_list")
    }

    def subset(mask):
        return {
            **summarize([rows[j] for j in np.flatnonzero(mask)]),
            "full": int(full[mask].sum()),
            "forced": int(forced[mask].sum()),
        }

    orders = []
    for layout in range(2):
        mask = x["layout"] == layout
        orders.append(
            {
                "overall": subset(mask),
                "by_target": {w: subset(mask & (targets == j)) for j, w in enumerate(DIAGONALS)},
            }
        )
    exact = measure(word, classes)
    short = measure(abbrev, classes)
    short.pop("passed")
    transitions = Counter((v["ids"][0], v["reason"], v["raw"]) for v in rows)
    return {
        "panel": panel["panel"],
        "model": panel["model"],
        "first": first,
        "overall": subset(np.ones(len(rows), dtype=bool)),
        "orders": orders,
        "groups": groups,
        "exact": exact,
        "abbreviation": short,
        "recovered": int((word & ~full).sum()),
        "lost": int((full & ~word).sum()),
        "lost_extra": sum(v["extra"] and bool(full[j]) for j, v in enumerate(rows)),
        "transitions": [[k, stop, raw, n] for (k, stop, raw), n in sorted(transitions.items())],
    }, rows
