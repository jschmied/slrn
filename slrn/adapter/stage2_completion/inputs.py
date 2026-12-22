"""Extend the #84 prompt at the assistant boundary only."""

from ..bench import WORDS, Renderer, require
from ..s1_data import sample
from ..stage2_conditional import inputs as prior
from ..stage2_fresh.inputs import check, digest, keyset

START = 8080
COUNT = prior.COUNT
UNION = "4eeaf4a20a321157fd507b1c5e225f404104ec05a53a084333329c2329d71284"
SUFFIX = " The selected record's code word is"
ASSISTANT = "Answer:" + SUFFIX
COLORS = (2518, 6303)


def extend(r, ids, codes):
    text = r.tok.decode(ids, clean_up_tokenization_spaces=False)
    head = "<|im_start|>system\n" + prior.SYSTEM + "<|im_end|>\n<|im_start|>user\n"
    require(text.startswith(head) and text.endswith(r.tail), "old template drift")
    user = text[len(head) : -len(r.tail)]
    chat = [
        {"role": "system", "content": prior.SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": ASSISTANT},
    ]
    completed = r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True)
    new = ids + r.encode(SUFFIX)
    require(completed == text + SUFFIX and r.encode(completed) == new, "prefix drift")
    for j in codes:
        token = r.values[j]
        require(
            token not in COLORS and r.encode(completed + " " + WORDS[j]) == new + (token,),
            "code boundary drift",
        )
    return new


def background(r, i, h):
    # The original renderer already verifies all twelve edit edges.
    row = prior.background(r, i, h)
    row["ids"] = [extend(r, ids, row["codes"]) for ids in row["ids"]]
    return row


def build(tok, fresh, inter, repl):
    seen = prior.ledger(fresh, inter, repl)
    previous = [sample("train", i) for i in range(prior.START, START)]
    check(previous, seen)
    seen.update(map(keyset, previous))
    require(len(seen) == 11760 and digest(sorted(seen)) == UNION, "conditional ledger drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "code list drift")
    require(
        all(r.encode(" " + word) == (t,) for word, t in zip(prior.ALIASES, COLORS, strict=True)),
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
        panels[name] = [background(r, i, h) for i, h in zip(indices, group, strict=True)]
    require(len(seen) == 12016, "panel overlap")
    return {
        "prior_sha256": UNION,
        "union_sha256": digest(sorted(seen)),
        "distinct": len(seen),
        "system": prior.SYSTEM,
        "ask": prior.ASK,
        "assistant": ASSISTANT,
        "suffix_ids": r.encode(SUFFIX),
        "aliases": prior.ALIASES,
        "alias_ids": COLORS,
        "assignments": prior.ASSIGNMENTS,
        "gold_bits": [b if s else a for s, a, b in prior.ASSIGNMENTS],
        "width": max(len(ids) for panel in panels.values() for t in panel for ids in t["ids"]),
        "mask": "independent causal rows, pad 0 on right",
        "positions": "start + arange(width)",
        **panels,
    }
