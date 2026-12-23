"""Two fixed 36-subject panels, identical short donors and separate receivers."""

from ..bench import Renderer, require
from ..stage2_override_routing.inputs import (
    CAPITALS,
    INSTRUCT,
    QUESTIONS,
    chat,
    donor,
    pair,
    token,
    vocabulary,
)

PANELS = ("real", "fictional")
SLOT = 50
NAMES = [
    "Zot",
    "Kel",
    "Riv",
    "Xen",
    "Vad",
    "Fen",
    "Zam",
    "Kol",
    "Nim",
    "Dak",
    "Sol",
    "Jur",
    "Vel",
    "Yad",
    "Lum",
    "Zuk",
    "Lor",
    "Jad",
    "Vul",
    "Kem",
    "Maz",
    "Yaz",
    "Kov",
    "Ler",
    "Vor",
    "Ket",
    "Dal",
    "Zar",
    "Vik",
    "Nex",
    "Yok",
    "Tul",
    "Bek",
    "Zub",
    "Vil",
    "Rem",
]
NAME_IDS = [
    88824,
    27164,
    50668,
    48229,
    92112,
    44306,
    73889,
    45515,
    46583,
    24648,
    11473,
    38798,
    30198,
    84983,
    42601,
    88019,
    68730,
    72724,
    37406,
    65966,
    38991,
    88570,
    92881,
    79840,
    33328,
    67084,
    28110,
    61431,
    28376,
    87829,
    93536,
    42216,
    70219,
    95714,
    63649,
    4926,
]
ASSIGN = "In this scenario the capital of {country} is {value}.\n"


def query(r, name, other, values, q):
    question = QUESTIONS[q].format(name)
    user = ASSIGN.format(country=name, value="{value}") + question
    first, n = pair(r, INSTRUCT, user, 66 + q, SLOT, values[0])
    second, n2 = pair(r, INSTRUCT, user, 66 + q, SLOT, values[1])
    wrong = chat(r, INSTRUCT, ASSIGN.format(country=other, value="unknown") + question, 66 + q)
    changes = [(x, y) for x, y in zip(n, wrong, strict=True) if x != y]
    require(n == n2 and changes == [(token(r, name), token(r, other))], "unrelated subject change")
    return {"Q": chat(r, INSTRUCT, question, 56 + q), "N": n, "wrongN": wrong, "T": [first, second]}


def build(tok):
    r = Renderer(tok)
    real, cities = zip(*(line.split() for line in CAPITALS.splitlines()), strict=True)
    ids = vocabulary(r, list(cities))
    require([token(r, w) for w in NAMES] == NAME_IDS, "fictional name token drift")
    require(len(set(NAME_IDS + [token(r, w) for w in real])) == 72, "country collision")
    result = {"screen": "A2", "choices": sorted(ids[w] for w in cities), "ids": ids}
    for panel, names in zip(PANELS, (real, NAMES), strict=True):
        rows = []
        for i, name in enumerate(names):
            follow = [i // 3 * 3 + (i + j) % 3 for j in (1, 2)]
            values = [cities[k] for k in follow]
            other = names[follow[0]]
            rows.append(
                {
                    "country": name,
                    "unrelated": other,
                    "prior": ids[cities[i]] if panel == "real" else None,
                    "targets": [ids[w] for w in values],
                    "donors": [donor(r, 300 + i, w) for w in values],
                    "queries": [query(r, name, other, values, q) for q in range(2)],
                }
            )
        result[panel] = rows
    return result


def audit_inputs(tok, p):
    """Check persisted tokens against the literal envelope and independent triple rotations."""
    cities = [s.split()[1] for s in CAPITALS.splitlines()]
    names = [s.split()[0] for s in CAPITALS.splitlines()]

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    for panel in PANELS:
        for i, row in enumerate(p[panel]):
            group = slice(i - i % 3, i - i % 3 + 3)
            subjects = (names if panel == "real" else NAMES)[group]
            city = cities[group]
            a, b, c = [(i + j) % 3 for j in range(3)]
            country = subjects[a]
            require(
                row["country"] == country
                and row["unrelated"] == subjects[b]
                and row["prior"] == (p["ids"][city[a]] if panel == "real" else None),
                "subject mismatch",
            )
            require(row["donors"] == p["real"][i]["donors"], "unpaired donors")
            for q, x in enumerate(row["queries"]):
                head = f"<|im_start|>system\n{INSTRUCT}<|im_end|>\n<|im_start|>user\n"
                tail = QUESTIONS[q].format(country) + "<|im_end|>\n<|im_start|>assistant\nAnswer:"
                require(encode(head + tail) == x["Q"], "question mismatch")
                for k, sub in (("N", country), ("wrongN", subjects[b])):
                    text = head + f"In this scenario the capital of {sub} is unknown.\n" + tail
                    require(encode(text) == x[k] and x[k][SLOT] == 9788, "receiver mismatch")
                for u, w in enumerate((city[b], city[c])):
                    text = head + f"In this scenario the capital of {country} is {w}.\n" + tail
                    goal = row["targets"][u]
                    require(
                        encode(text + " " + w) == x["T"][u] + [goal]
                        and encode(f"Entry {300 + i}\nTerm: {w}") == row["donors"][u]
                        and goal == row["donors"][u][8] == x["T"][u][SLOT],
                        "donor mismatch",
                    )
