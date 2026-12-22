"""A single fully crossed grid shared by the two frozen models."""

from itertools import permutations, product
from random import Random

from ..bench import GAP, Renderer, _draw, require
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_writer_moments import inputs as wm

COUNT = 48
DIRECTIONS = ("north", "east", "south", "west")
TURNS = ("straight", "right", "back", "left")
LETTERS = "ABCD"
TOKENS = (362, 425, 356, 422)
PRIOR = "dbf9635c69244d18d7c110ec7bb306d6deacfbaaa30f3093ff5b59fb64263206"
SYSTEM = "Apply the turn to the initial heading. Straight keeps the heading, right turns 90 degrees clockwise, back reverses it and left turns 90 degrees counterclockwise. Reply with only the letter for the final heading."


def ledger(*prior):
    seen = wm.ledger(*prior[:-1])
    for i in range(320):
        a = _draw(16, i, "dev", Random(f"slrn-s2/115/dev/{i}"))
        b = wm.grow(a, 32, i)
        seen.update(keyset(h) for h in (a, b, wm.grow(b, 64, i)))
    require(
        len(seen) == prior[-1]["distinct"] == 16880
        and digest(sorted(seen)) == prior[-1]["union"] == PRIOR,
        "moment ledger drift",
    )
    return seen


def decks():
    result = []
    for seed in (119, 120, 121):
        deck = list(permutations(range(4))) * 2
        Random(seed).shuffle(deck)
        result.append(deck)
    return list(zip(*result, strict=True))


def oracle(lines):
    heading = next(x for x in lines[:2] if "initial heading" in x).split()[-1][:-1]
    turn = next(x for x in lines[:2] if "the turn" in x).split()[-1][:-1]
    right = {"north": "east", "east": "south", "south": "west", "west": "north"}
    for _ in range({"straight": 0, "right": 1, "back": 2, "left": 3}[turn]):
        heading = right[heading]
    card = dict(line.split(" maps to ") for line in lines[3:7])
    require(set(card) == set(DIRECTIONS) and set(card.values()) == set(LETTERS), "malformed card")
    return card[heading]


def prompt(r, lines):
    user = "\n".join(lines)
    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user + r.tail
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text,
        "chat template drift",
    )
    ids = r.encode(text)
    for letter, token in zip(LETTERS, TOKENS, strict=True):
        require(r.encode(text + " " + letter) == ids + (token,), "answer boundary drift")
    return ids


def check_edits(rows):
    for j, row in enumerate(rows):
        for factor, step in (("heading", 16), ("turn", 4), ("remap", 1)):
            start = j - step * row[factor]
            group = rows[start : start + 4 * step : step]
            require({x["gold"] for x in group} == set(TOKENS), "factor shortcut")
            for other in group[: row[factor]]:
                diff = sum(x != y for x, y in zip(row["ids"], other["ids"], strict=True))
                require(diff == (4 if factor == "remap" else 1), "factor edit drift")


def background(r, i, h, deck):
    x, y = list(dict.fromkeys(name for name, _ in h.keys))[:2]
    order, base, shifts = deck
    rows = []
    for layout, a, b, m in product(range(2), range(4), range(4), range(4)):
        card = [base[(j + shifts[m]) % 4] for j in range(4)]
        d = (a + b) % 4
        facts = [
            f"{x} reports the initial heading is {DIRECTIONS[a]}.",
            f"{y} reports the turn is {TURNS[b]}.",
        ]
        lines = [
            facts[layout],
            facts[1 - layout],
            "Use this card to answer.",
            *(f"{DIRECTIONS[j]} maps to {LETTERS[card[j]]}" for j in order),
            "Which letter gives the final heading?",
        ]
        require(oracle(lines) == LETTERS[card[d]], "direction oracle drift")
        ids = prompt(r, lines)
        rows.append(
            {
                "layout": layout,
                "heading": a,
                "turn": b,
                "remap": m,
                "card": card,
                "direction": d,
                "line": order.index(d),
                "gold": TOKENS[card[d]],
                "ids": ids,
                "end": len(ids) - 1,
            }
        )
    check_edits(rows)
    return {
        "index": i,
        "keys": h.keys,
        "start": len(r.render(h).original) + GAP,
        "order": order,
        "base": base,
        "shifts": shifts,
        "rows": rows,
    }


def build(tok, *prior):
    seen = ledger(*prior)
    r = Renderer(tok)
    require(GAP == 512 and digest(r.values) == prior[2]["values_sha256"], "vocabulary or gap drift")
    cases = []
    prompts = set()
    for i, deck in enumerate(decks()):
        h = _draw(16, i, "dev", Random(f"slrn-s2/118/dev/{i}"))
        require(keyset(h) not in seen, "background overlap")
        seen.add(keyset(h))
        case = background(r, i, h, deck)
        cases.append(case)
        prompts.update(row["ids"] for row in case["rows"])
    require(len(cases) == COUNT and len(seen) == 16928 and len(prompts) == 6144, "incomplete panel")
    return {
        "prior": PRIOR,
        "distinct": len(seen),
        "union": digest(sorted(seen)),
        "width": max(map(len, prompts)),
        "cases": cases,
        "tokens": TOKENS,
        "models": ["1.5", "3"],
    }
