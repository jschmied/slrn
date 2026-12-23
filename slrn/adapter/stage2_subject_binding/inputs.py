"""Construct the crossed panel and independently verify the sealed token arrays."""

from ..bench import Renderer, require
from ..stage2_explicit_override.inputs import ASSIGN, NAME_IDS, NAMES
from ..stage2_override_routing.inputs import (
    CAPITALS,
    INSTRUCT,
    QUESTIONS,
    chat,
    donor,
    token,
    vocabulary,
)

CITIES = [line.split()[1] for line in CAPITALS.splitlines()]
SLOTS = (50, 60)
# Batch bits are order, assignment, phrasing, queried subject.
FLIPS = {"query": 1, "assignment": 4, "order": 8, "joint": 12}


def batch_id(i):
    return f"{i:04b}"


def changes(x, y):
    return [i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b]


def build(tok):
    r = Renderer(tok)
    ids = vocabulary(r, CITIES)
    require(
        [token(r, w) for w in NAMES] == NAME_IDS and len(set(NAME_IDS + list(ids.values()))) == 73,
        "vocabulary collision or drift",
    )
    by_id = {ids[w]: w for w in CITIES}
    pairs = []
    for i in range(36):
        j = 3 * (i // 3) + (i + 1) % 3
        v = [CITIES[i], CITIES[j]]
        pairs.append(
            {
                "subjects": [NAMES[i], NAMES[j]],
                "cities": [ids[w] for w in v],
                "donors": [donor(r, 300 + i, w) for w in v],
            }
        )
    batches = {}
    for b in range(16):
        order, swap, h, k = map(int, batch_id(b))
        rows = []
        for i, pair in enumerate(pairs):
            names = pair["subjects"]
            city = pair["cities"]
            physical = [city[order ^ swap], city[1 ^ order ^ swap]]
            # Render literal records, then mask known positions for the other arms.
            labels = names[::-1] if order else names
            words = [by_id[tid] for tid in physical]
            lines = "".join(
                ASSIGN.format(country=name, value=w) for name, w in zip(labels, words, strict=True)
            )
            t = chat(r, INSTRUCT, lines + QUESTIONS[h].format(names[k]), 76 + h)
            require([t[s] for s in SLOTS] == physical, "physical order")
            n = t.copy()
            n[50] = n[60] = 9788
            repeat = n.copy()
            repeat[48] = repeat[58] = NAME_IDS[3 * (i // 3) + (i + 2) % 3]
            sources = []
            for slot in SLOTS:
                src = n.copy()
                src[slot] = t[slot]
                sources.append(src)
            rows.append(
                {
                    "T": t,
                    "N": n,
                    "repeatN": repeat,
                    "matched": sources,
                    "target": city[k ^ swap],
                    "rival": city[1 ^ k ^ swap],
                    "edges": {a: (b ^ flip) * 36 + i for a, flip in FLIPS.items()},
                }
            )
        batches[batch_id(b)] = rows
    for b, rows in enumerate(batches.values()):
        for i, row in enumerate(rows):
            row["changes"] = {
                a: changes(row["T"], batches[batch_id(b ^ flip)][i]["T"])
                for a, flip in FLIPS.items()
            }
    return {
        "screen": "A3",
        "choices": sorted(ids[w] for w in CITIES),
        "pairs": pairs,
        "batches": batches,
    }


def audit_inputs(tok, p):
    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    head = "<|im_start|>system\n" + INSTRUCT + "<|im_end|>\n<|im_start|>user\n"
    tail = "<|im_end|>\n<|im_start|>assistant\nAnswer:"
    seen = set()
    for i, pair in enumerate(p["pairs"]):
        start = i - i % 3
        a, b, c = [start + (i + j) % 3 for j in range(3)]
        subjects = [NAMES[a], NAMES[b]]
        cities = [CITIES[a], CITIES[b]]
        ids = [enc(" " + w)[0] for w in cities]
        require(
            pair
            == {
                "subjects": subjects,
                "cities": ids,
                "donors": [enc(f"Entry {300 + i}\nTerm: {w}") for w in cities],
            },
            "pair drift",
        )
        for idx in range(16):
            o, s, h, k = map(int, batch_id(idx))
            row = p["batches"][batch_id(idx)][i]
            mapping = dict(zip(subjects, cities[::-1] if s else cities, strict=True))
            asked = subjects[k]
            target, rival = [enc(" " + mapping[name])[0] for name in (asked, subjects[1 - k])]
            require((target, rival) == (row["target"], row["rival"]), "lookup drift")
            names = subjects[::-1] if o else subjects
            first, last = map(mapping.get, names)
            question = QUESTIONS[h].format(asked)
            variants = [
                (row["T"], names, first, last),
                (row["N"], names, "unknown", "unknown"),
                (row["matched"][0], names, first, "unknown"),
                (row["matched"][1], names, "unknown", last),
                (row["repeatN"], [NAMES[c]] * 2, "unknown", "unknown"),
            ]
            for x, (left, right), v, w in variants:
                prompt = (
                    head
                    + f"In this scenario the capital of {left} is {v}.\n"
                    + f"In this scenario the capital of {right} is {w}.\n"
                    + question
                    + tail
                )
                require(enc(prompt) == x and len(x) == 76 + h, "literal prompt")
                for word, tid in zip(cities, ids, strict=True):
                    require(enc(prompt + " " + word) == x + [tid], "answer boundary")
            t = row["T"]
            seen.add(tuple(t))
            require(
                changes(t, row["N"]) == list(SLOTS)
                and changes(row["repeatN"], row["N"]) == [48, 58],
                "neutral masks",
            )
            for src, slot in zip(row["matched"], SLOTS, strict=True):
                require(changes(src, row["N"]) == [slot], "isolated source")
            masks = {
                "query": [67 + h],
                "assignment": [50, 60],
                "order": [48, 50, 58, 60],
                "joint": [48, 58],
            }
            require(row["changes"] == masks, "mask drift")
            for name, bits in zip(
                masks,
                [(o, s, h, 1 - k), (o, 1 - s, h, k), (1 - o, s, h, k), (1 - o, 1 - s, h, k)],
                strict=True,
            ):
                key = "".join(map(str, bits))
                other = p["batches"][key][i]
                require(
                    row["edges"][name] == 36 * int(key, 2) + i
                    and changes(t, other["T"]) == masks[name]
                    and other["target"] == (target if name == "order" else rival),
                    "counterfactual mismatch",
                )
                if name == "assignment":
                    require(row["N"] == other["N"], "assignment leaked into N")
                if name == "joint":
                    require(row["repeatN"] == other["repeatN"], "repeated name drift")
    require(len(seen) == 576, "duplicate or missing text rows")
