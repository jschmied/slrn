"""Freeze both ordered grids, including any panels skipped at the first pass."""

from itertools import product
from random import Random

from ..bench import GAP, WORDS, Renderer, _draw, require
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_value_position.inputs import exclusions, grow

PRIOR = "1660a145974bb62ed07477433ac62e356d7287d28a955e863b5ef3124270fcf5"
COUNT = 96
SYSTEM = {
    "path": "Follow exactly two arrows from the specified start. Answer with only the final word.",
    "compass": "Combine the two moves on a map. Answer with one lowercase compass word.",
}
VERTICAL = ("north", "south")
HORIZONTAL = ("east", "west")
DIAGONALS = [v + h for v, h in product(VERTICAL, HORIZONTAL)]


def prompt(r, task, lines, ask, answers, tokens):
    user = "\n".join([*lines, ask])
    chat = [
        {"role": "system", "content": SYSTEM[task]},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    text = "<|im_start|>system\n" + SYSTEM[task] + "<|im_end|>\n<|im_start|>user\n" + user + r.tail
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text,
        "chat envelope drift",
    )
    ids = r.encode(text)
    for word, token in zip(answers, tokens, strict=True):
        require(r.encode(text + " " + word) == ids + (token,), "answer boundary drift")
    return text, ids


def background(r, p, i, h):
    names = list(dict.fromkeys(name for name, _ in h.keys))[:3]
    task = "compass" if p % 2 else "path"
    n = 2 if p % 2 else 3
    if task == "path":
        pool = [j for j in range(len(WORDS)) if j not in h.labels]
        draw = Random(f"slrn-s2/107/path/{p}/{i}").sample(pool, 6)
        mid = [WORDS[j] for j in draw[:3]]
        answers = [WORDS[j] for j in draw[3:]]
        ask = f"Start at {names[i % 3]}. Where do you end after two arrows?"
    else:
        mid = []
        answers = DIAGONALS
        ask = "In which diagonal direction is the marker from its starting point after both moves?"
    tokens = []
    for word in answers:
        (token,) = r.encode(" " + word)
        tokens.append(token)
    rows = []
    for layout, a, b in product(range(2), range(n), range(n)):
        if task == "path":
            groups = [
                [(x + " ->", mid[(k + a) % 3]) for k, x in enumerate(names)],
                [(x + " ->", answers[(k + b) % 3]) for k, x in enumerate(mid)],
            ]
            gold = tokens[(i + a + b) % 3]
        else:
            groups = [
                [(names[k] + " moves the marker one step", word)]
                for k, word in enumerate((VERTICAL[a], HORIZONTAL[b]))
            ]
            gold = tokens[2 * a + b]
        order = [layout, 1 - layout]
        lines = []
        for j in order:
            for left, word in groups[j]:
                line = left + " " + word
                require(
                    r.encode(line) == r.encode(left) + (r.values[WORDS.index(word)],),
                    "fact token boundary drift",
                )
                lines.append(line + ("." if n == 2 else ""))
        text, ids = prompt(r, task, lines, ask, answers, tokens)
        rows.append(
            {
                "layout": layout,
                "a": a,
                "b": b,
                "text": text,
                "ids": ids,
                "end": len(ids) - 1,
                "gold": gold,
            }
        )
    for j, row in enumerate(rows):
        for factor, step in (("a", n), ("b", 1)):
            if row[factor]:
                base = rows[j - step * row[factor]]
                changes = sum(x != y for x, y in zip(row["ids"], base["ids"], strict=True))
                require(changes == (3 if n == 3 else 1), "factor edit changed context")
    return {
        "index": i,
        "keys": h.keys,
        "start": len(r.render(h).original) + GAP,
        "intermediates": [r.values[WORDS.index(w)] for w in mid],
        "tokens": tokens,
        "rows": rows,
    }


def build(tok, fresh, inter, repl):
    seen = exclusions(fresh, inter, repl)
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/104/dev/{i}"))
        m = grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, grow(m, 64, i)))
    require(len(seen) == 13808 and digest(sorted(seen)) == PRIOR, "vp1 ledger drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"] and GAP == 512, "vocabulary or gap drift")
    words = (*VERTICAL, *HORIZONTAL, *DIAGONALS)
    pins = (10200, 9806, 10984, 9710, 40829, 52242, 41452, 52985)
    require(
        all(r.encode(" " + w) == (t,) for w, t in zip(words, pins, strict=True)), "direction drift"
    )
    panels = []
    factual = set()
    for p in range(4):
        cases = []
        for i in range(COUNT):
            h = _draw(16, i, "dev", Random(f"slrn-s2/107/dev/{p}/{i}"))
            require(keyset(h) not in seen, "reused background")
            seen.add(keyset(h))
            case = background(r, p, i, h)
            for row in case["rows"]:
                facts = row["text"].rsplit("\n", 3)[0]
                require(facts not in factual, "repeated facts")
                factual.add(facts)
            cases.append(case)
        width = max(len(row["ids"]) for c in cases for row in c["rows"])
        panels.append(
            {
                "panel": p,
                "model": "1.5" if p < 2 else "3",
                "task": "compass" if p % 2 else "path",
                "width": width,
                "cases": cases,
            }
        )
    require(len(seen) == 14192 and len(factual) == 4992, "incomplete ledger")
    return {
        "prior": PRIOR,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "panels": panels,
        "mask": "independent causal rows; consume 0 through end inclusive; right pad 0",
    }
