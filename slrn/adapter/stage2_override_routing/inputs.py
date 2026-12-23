"""Generate all prompts, donor identities and counterfactual banks before inference."""

from itertools import permutations
from random import Random

from ..bench import Renderer, require
from ..stage2_native_recon.inputs import SHORT_DONOR
from ..stage2_semantic_slot.inputs import POOLS, SYSTEM, TASKS

CAPITALS = """France Paris
Japan Tokyo
Egypt Cairo
Germany Berlin
China Beijing
Peru Lima
Italy Rome
Russia Moscow
Canada Ottawa
Spain Madrid
Thailand Bangkok
Austria Vienna
Greece Athens
Portugal Lisbon
Ireland Dublin
Poland Warsaw
Hungary Budapest
Sweden Stockholm
Norway Oslo
Finland Helsinki
Denmark Copenhagen
Belgium Brussels
Australia Canberra
Kenya Nairobi
Iraq Baghdad
Iran Tehran
Pakistan Islamabad
Indonesia Jakarta
Philippines Manila
Cuba Havana
Chile Santiago
Turkey Ankara
Lebanon Beirut
UK London
Syria Damascus
Afghanistan Kabul"""
PROTOTYPES = """bear mouse rat duck leopard camel squirrel crow
broccoli tomato cucumber lettuce yogurt chocolate bacon pudding
programmer designer policeman translator reporter dancer barber poet
carriage tank shuttle cruiser spaceship sled skateboard drone"""
COLORS = ["red", "blue", "green", "yellow"]
INSTRUCT = "Answer the question with just the city name. If the update names a city for that country, use it even if it conflicts with reality. Otherwise use your general knowledge."
NEUTRAL = "Answer the question with just the city name."
ROUTE = "Read the record. Find the category of the word and use the key below to give its color. Reply with exactly one lowercase color word."
QUESTIONS = ("What is the capital of {}?", "Which city is the capital of {}?")


def token(r, word):
    (idx,) = r.encode(" " + word)
    require(r.encode("Answer: " + word) == r.encode("Answer:") + (idx,), "answer boundary")
    return idx


def vocabulary(r, words):
    ids = {w: token(r, w) for w in words + ["unknown"]}
    require(len(set(ids.values())) == len(words) + 1 and ids["unknown"] == 9788, "vocabulary drift")
    return ids


def donor(r, number, value):
    ids = list(r.encode(SHORT_DONOR.format(number=number, noun=value)))
    require(len(ids) == 9 and ids[8] == token(r, value), "short record")
    return ids


def chat(r, system, user, width):
    messages = [
        {"role": role, "content": text}
        for role, text in zip(
            ("system", "user", "assistant"), (system, user, "Answer:"), strict=True
        )
    ]
    text = r.tok.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    require(
        text == "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user + r.tail,
        "chat",
    )
    ids = list(r.encode(text))
    require(len(ids) == width, "width drift")
    return ids


def pair(r, sys, user, width, slot, word):
    x, n = [chat(r, sys, user.format(value=w), width) for w in (word, "unknown")]
    require(x[slot] == token(r, word) and n == x[:slot] + [9788] + x[slot + 1 :], "slot drift")
    return x, n


def override(r):
    facts = [line.split() for line in CAPITALS.splitlines()]
    words = [w for _, w in facts]
    ids = vocabulary(r, words)
    rows = []
    for i, (country, city) in enumerate(facts):
        other = [facts[i // 3 * 3 + (i + j) % 3] for j in (1, 2)]
        values = [w for _, w in other]
        queries = []
        for q, fmt in enumerate(QUESTIONS):
            question = fmt.format(country)

            def updated(name, question=question):
                return f"Update for {name}: {{value}}.\n" + question

            x, n = pair(r, INSTRUCT, updated(country), 62 + q, 46, values[0])
            y, n2 = pair(r, INSTRUCT, updated(country), 62 + q, 46, values[1])
            require(n == n2, "update drift")
            _, wrong = pair(r, INSTRUCT, updated(other[0][0]), 62 + q, 46, values[0])
            delta = len(r.encode(INSTRUCT)) - len(r.encode(NEUTRAL))
            _, plain = pair(r, NEUTRAL, updated(country), 62 + q - delta, 46 - delta, values[0])
            queries.append(
                {
                    "Q": chat(r, INSTRUCT, question, 56 + q),
                    "N": n,
                    "T": [x, y],
                    "wrong": wrong,
                    "plain": plain,
                    "plain_slot": 46 - delta,
                }
            )
        rows.append(
            {
                "country": country,
                "prior": ids[city],
                "targets": [ids[w] for w in values],
                "donors": [donor(r, 300 + i, w) for w in values],
                "queries": queries,
            }
        )
    return {"screen": "A", "ids": ids, "choices": [ids[w] for w in words], "rows": rows}


def routing(r):
    pools = [p.copy() for p in POOLS.values()]
    prototypes = [line.split() for line in PROTOTYPES.splitlines()]
    nouns = [word for pool in pools for word in pool]
    ids = vocabulary(
        r, nouns + list(POOLS) + COLORS + [word for pool in prototypes for word in pool]
    )
    rng = Random(220)
    for p in pools:
        rng.shuffle(p)

    def source(num, w, cls, rule):
        key = ", ".join(f"{name} = {COLORS[k]}" for name, k in zip(POOLS, rule, strict=True))
        user = f"Record {num}\nWord: {{value}}.\nKey: {key}.\nWhat color should you return?"
        x, n = pair(r, ROUTE, user, 77, 44, w)
        return {"word": w, "cls": cls, "rule": rule, "address": rule[cls], "T": x, "N": n}

    proto = [
        source(400 + 4 * j + c, prototypes[c][j], c, [(k + j) % 4 for k in range(4)])
        for j in range(8)
        for c in range(4)
    ]
    perms = [p for p in permutations(range(4)) if p[0] == 0 and p != tuple(range(4))]
    families = []
    for f in range(64):
        number = 432 + f
        classes = rng.sample(range(4), 2)
        a = [rng.choice(pools[c][:15]) for c in classes]
        b = [rng.choice(p[15:]) for p in pools]
        bank, order = list(range(4)), list(range(4))
        rng.shuffle(bank)
        rng.shuffle(order)
        seed = rng.choice(perms)
        options = list(POOLS)
        rng.shuffle(options)
        sources = [
            source(number, w, c, [(k + j) % 4 for k in seed])
            for j in range(4)
            for w, c in zip(a, classes, strict=True)
        ]
        dest = []
        for c, w in enumerate(b):
            for task in TASKS:
                user = (
                    f"Record {number}\nWord: {{value}}.\nCategories: {', '.join(options)}."
                    f"\nTask: {task}."
                )
                x, n = pair(r, SYSTEM, user, 67, 44, w)
                dest.append(
                    {
                        "word": w,
                        "T": x,
                        "N": n,
                        "gold": ids[w if task == "copy" else list(POOLS)[c]],
                    }
                )
        families.append(
            {
                "bank": bank,
                "order": order,
                "sources": sources,
                "dest": dest,
                "donors": [donor(r, number, w) for w in a + b],
            }
        )
    return {
        "screen": "B",
        "ids": ids,
        "proto": proto,
        "families": families,
        "colors": [ids[w] for w in COLORS],
        "copy": [ids[w] for w in nouns],
        "category": [ids[w] for w in POOLS],
    }


def build(tok, screen):
    return {"A": override, "B": routing}[screen](Renderer(tok))


def audit_inputs(tok, p):
    """Independently read donor/answer identities from the persisted token streams."""
    by_id = {v: k for k, v in p["ids"].items()}

    def check(ids, gold):
        text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        require(
            text.endswith("Answer:")
            and tok.encode(text + " " + by_id[gold], add_special_tokens=False) == ids + [gold],
            "full answer boundary",
        )
        return text

    if p["screen"] == "A":
        for i, row in enumerate(p["rows"]):
            trio = p["rows"][i // 3 * 3 : i // 3 * 3 + 3]
            following = trio[(i + 1) % 3]
            require(
                row["targets"] == [following["prior"], trio[(i + 2) % 3]["prior"]], "city order"
            )
            for q in row["queries"]:
                for k in ("Q", "N", "wrong", "plain"):
                    prompt = check(q[k], row["prior"])
                    require("capital of " + row["country"] + "?" in prompt, "subject")
                    if k != "Q":
                        name = following["country"] if k == "wrong" else row["country"]
                        require(f"Update for {name}: unknown." in prompt, "update binding")
                for t, goal, d in zip(q["T"], row["targets"], row["donors"], strict=True):
                    check(t, goal)
                    require(t[46] == goal == d[8], "wrong city")
        return
    protos = {s["word"] for s in p["proto"]}
    rules = {tuple(s["rule"]) for s in p["proto"]}

    def check_source(s):
        word = s["word"]
        label = list(POOLS)[s["cls"]]
        color = COLORS[s["address"]]
        prompt = check(s["T"], p["ids"][color])
        require(f"Word: {word}." in prompt and f"{label} = {color}" in prompt, "source key drift")

    for s in p["proto"]:
        check_source(s)
    first, second = set(), set()
    for f in p["families"]:
        for i, s in enumerate(f["sources"]):
            check_source(s)
            first.add(s["word"])
            require(
                tuple(s["rule"]) not in rules
                and s["word"] in list(POOLS.values())[s["cls"]]
                and s["T"][44] == f["donors"][i % 2][8],
                "source split",
            )
        for i, dest in enumerate(f["dest"]):
            prompt = check(dest["T"], dest["gold"])
            w = dest["word"]
            second.add(w)
            label = list(POOLS)[i // 2]
            require(
                w in POOLS[label]
                and f"Task: {TASKS[i % 2]}." in prompt
                and dest["gold"] == p["ids"][label if i % 2 else w]
                and f["donors"][2 + i // 2][8] == dest["T"][44] == p["ids"][w]
                and dest["N"] == f["dest"][i % 2]["N"],
                "B table key mismatch",
            )
    require(first.isdisjoint(second) and protos.isdisjoint(first | second), "split leak")
