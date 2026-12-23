"""One sealed draw with two distinct 4 by 4 tasks per order."""

from itertools import permutations, product
from random import Random

from ..bench import GAP, Renderer, _draw, require
from ..stage2_forced_choice import inputs as fc
from ..stage2_forced_choice.inputs import COUNT, DIRECTIONS, LETTERS, TURNS
from ..stage2_fresh.inputs import digest, keyset

TASKS = ("C", "T")
TOKENS = (fc.TOKENS, (10200, 10984, 9806, 9710))
PRIOR = "1d6c464d6b9c249637a9de2641bc481ffd8d5b6248dc0539fa3edd31b73b6726"
SYSTEM = (
    "Use the supplied final heading and the card. Reply with only the letter for the final heading.",
    "Apply the turn to the initial heading. Straight keeps the heading, right turns 90 degrees clockwise, back reverses it and left turns 90 degrees counterclockwise. Reply with only the direction word for the final heading.",
)


def ledger(*prior):
    seen = fc.ledger(*prior[:-1])
    for i in range(COUNT):
        seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/118/dev/{i}"))))
    require(
        len(seen) == prior[-1]["distinct"] == 16928
        and digest(sorted(seen)) == prior[-1]["union"] == PRIOR,
        "combined ledger drift",
    )
    return seen


def decks():
    result = []
    for seed in (124, 125, 126):
        deck = list(permutations(range(4))) * 2
        Random(seed).shuffle(deck)
        result.append(deck)
    return list(zip(*result, strict=True))


def prompt(r, task, lines):
    user = "\n".join(lines)
    chat = [
        {"role": "system", "content": SYSTEM[task]},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = "<|im_start|>system\n" + SYSTEM[task] + "<|im_end|>\n<|im_start|>user\n" + user + r.tail
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text,
        "chat template drift",
    )
    ids = r.encode(text)
    for word, token in zip((LETTERS, DIRECTIONS)[task], TOKENS[task], strict=True):
        require(r.encode(text + " " + word) == ids + (token,), "answer boundary drift")
    return ids


def oracle(task, lines):
    heading = next(v for v in lines if "reports the" in v and "heading is" in v).split()[-1][:-1]
    if task == 0:
        lookup = dict(v.split(" maps to ") for v in lines if " maps to " in v)
        require(
            set(lookup) == set(DIRECTIONS) and set(lookup.values()) == set(LETTERS),
            "malformed card",
        )
        return lookup[heading]
    turn = next(v for v in lines if "reports the turn" in v).split()[-1][:-1]
    right = {"north": "east", "east": "south", "south": "west", "west": "north"}
    for _ in range({"straight": 0, "right": 1, "back": 2, "left": 3}[turn]):
        heading = right[heading]
    return heading


def check_edits(rows):
    for j, row in enumerate(rows):
        for factor, step in (("first", 4), ("second", 1)):
            start = j - step * row[factor]
            group = rows[start : start + 4 * step : step]
            require({x["gold"] for x in group} == set(TOKENS[row["task"]]), "factor shortcut")
            expected = 4 if row["task"] == 0 and factor == "second" else 1
            for other in group[: row[factor]]:
                require(
                    len(row["ids"]) == len(other["ids"])
                    and sum(a != b for a, b in zip(row["ids"], other["ids"], strict=True))
                    == expected,
                    "factor edit drift",
                )


def background(r, i, h, deck):
    x, y = list(dict.fromkeys(name for name, _ in h.keys))[:2]
    order, base, shifts = deck
    rows = []
    for task, layout, a, b in product(range(2), range(2), range(4), range(4)):
        if task == 0:
            card = [base[(j + shifts[b]) % 4] for j in range(4)]
            report = f"{x} reports the final heading is {DIRECTIONS[a]}."
            block = [
                f"{y} provides this card.",
                *(f"{DIRECTIONS[j]} maps to {LETTERS[card[j]]}" for j in order),
            ]
            lines = [*block, report] if layout else [report, *block]
            lines.append("Which letter gives the final heading?")
            target = card[a]
            line = order.index(a)
            answer = LETTERS[target]
        else:
            facts = [
                f"{x} reports the initial heading is {DIRECTIONS[a]}.",
                f"{y} reports the turn is {TURNS[b]}.",
            ]
            lines = [facts[layout], facts[1 - layout], "What is the final heading?"]
            target = (a + b) % 4
            line = -1
            card = [-1] * 4
            answer = DIRECTIONS[target]
        require(oracle(task, lines) == answer, "rendered answer drift")
        ids = prompt(r, task, lines)
        rows.append(
            {
                "task": task,
                "layout": layout,
                "first": a,
                "second": b,
                "card": card,
                "line": line,
                "ids": ids,
                "end": len(ids) - 1,
                "gold": TOKENS[task][target],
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
    old = {tuple(row["ids"]) for c in prior[-1]["cases"] for row in c["rows"]}
    cases = []
    prompts = set()
    for i, deck in enumerate(decks()):
        h = _draw(16, i, "dev", Random(f"slrn-s2/123/dev/{i}"))
        require(keyset(h) not in seen, "background overlap")
        seen.add(keyset(h))
        case = background(r, i, h, deck)
        cases.append(case)
        prompts.update(row["ids"] for row in case["rows"])
    require(
        len(cases) == COUNT
        and len(seen) == 16976
        and len(prompts) == 3072
        and prompts.isdisjoint(old),
        "panel overlap or missing prompts",
    )
    return {
        "prior": PRIOR,
        "distinct": len(seen),
        "union": digest(sorted(seen)),
        "width": max(map(len, prompts)),
        "cases": cases,
        "tokens": TOKENS,
        "models": ["1.5", "3"],
    }
