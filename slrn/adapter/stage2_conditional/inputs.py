"""One fixed three-record question and eight independent causal rows per history."""

from itertools import combinations, product
from random import Random

from ..bench import GAP, WORDS, Renderer, _draw, require, stem
from ..s1_data import sample
from ..stage2_format.inputs import COUNT, PRIOR
from ..stage2_fresh.inputs import EXTENDED, check, digest, keyset
from ..stage2_replication.inputs import dev, prior_keys

START = 7824
UNION = "1806621930cb2e3e9c414db33200f16197dd7f5b18a8ec89c7b812f842771123"
LAYOUTS = ("SRB", "SBR", "RBS", "BRS")
ASSIGNMENTS = tuple(product(range(2), repeat=3))
ALIASES = ("red", "blue")
PREFIX = {"S": "Selector:", "R": "red:", "B": "blue:"}
SYSTEM = "Follow the selector. Answer with only the code word of the selected record."
ASK = "What is the code word of the record named by the selector?"


def ledger(fresh, inter, repl):
    prior = prior_keys(fresh, inter)
    replication = dev(93)
    require(
        check(replication, prior) == repl["keysets_sha256"]
        and digest(sorted(prior)) == repl["prior_sha256"],
        "replication drift",
    )
    prior.update(map(keyset, replication))
    pilot = [_draw(16, i, "dev", Random(f"slrn-s2/96/dev/{i}")) for i in range(COUNT)]
    check(pilot, prior)
    prior.update(map(keyset, pilot))
    require(len(prior) == 11248 and digest(sorted(prior)) == PRIOR, "pilot drift")
    panels = [sample("train", i) for i in range(EXTENDED, START)]
    check(panels, prior)
    prior.update(map(keyset, panels))
    require(len(prior) == 11504 and digest(sorted(prior)) == UNION, "format ledger drift")
    return prior


def roles(i, h):
    relations = {}
    for name, relation in h.keys:
        relations.setdefault(name, set()).add(relation)
    groups = [frozenset(relations[name]) for name, _ in h.keys]
    choices = [
        triple
        for triple in combinations(range(len(groups)), 3)
        if len({groups[j] for j in triple}) == 3
    ]
    require(len(groups) == 16 and len(choices) == 256, "rectangle drift")
    rng = Random(f"slrn-s2/102/conditional/{i}")
    slots = dict(zip(LAYOUTS[i % 4], rng.choice(choices), strict=True))
    pool = [j for j, word in enumerate(WORDS) if word not in ALIASES and j not in h.labels]
    return slots, rng.sample(pool, 2)


def prompt(r, lines, values, order, candidates):
    user = "\n".join([*(lines[k] + " " + values[k] + "." for k in order), ASK])
    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    head = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n"
    text = head + user + r.tail
    ids = r.encode(text)
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text,
        "chat boundary drift",
    )
    built = r.encode(head)
    positions = {}
    for k in order:
        built += r.encode(lines[k])
        positions[k] = len(built)
        token = r.encode(" " + values[k])
        require(len(token) == 1, "multi-token edit")
        built += token + r.encode(".\n")
    require(built + r.encode(ASK + r.tail) == ids, "record boundary drift")
    for j in candidates:
        require(r.encode(text + " " + WORDS[j]) == ids + (r.values[j],), "answer drift")
    return ids, positions


def background(r, i, h):
    slots, codes = roles(i, h)
    order = LAYOUTS[i // 4 % 4]
    lines = {k: PREFIX[k] + stem(*h.keys[j]) for k, j in slots.items()}
    row = r.render(h)
    require(len(row.gap) == GAP == 512, "gap drift")
    prompts = []
    for s, a, b in ASSIGNMENTS:
        values = {"S": ALIASES[s], "R": WORDS[codes[a]], "B": WORDS[codes[b]]}
        ids, offsets = prompt(r, lines, values, order, codes)
        if not prompts:
            positions = offsets
        require(offsets == positions, "edit moved a slot")
        prompts.append(ids)
    for j, ids in enumerate(prompts):
        for role, bit in zip("SRB", (4, 2, 1), strict=True):
            if not j & bit:
                pair = zip(ids, prompts[j ^ bit], strict=True)
                require(
                    [n for n, (a, b) in enumerate(pair) if a != b] == [positions[role]],
                    "edit changed context",
                )
    return {
        "index": i,
        "slots": slots,
        "write": LAYOUTS[i % 4],
        "cue": order,
        "codes": codes,
        "tokens": [r.values[j] for j in codes],
        "positions": positions,
        "start": len(row.original) + GAP,
        "history_sha256": digest([h.keys, h.labels, row.original, row.gap]),
        "ids": prompts,
    }


def build(tok, fresh, inter, repl):
    prior = ledger(fresh, inter, repl)
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "code list drift")
    panels = {}
    for name, start, size in (
        ("preflight", 0, 16),
        ("screen", START, COUNT),
        ("validation", START + COUNT, COUNT),
    ):
        indices = range(start, start + size)
        group = [sample("train", i) for i in indices]
        if name != "preflight":
            check(group, prior)
            prior.update(map(keyset, group))
        panels[name] = [background(r, i, h) for i, h in zip(indices, group, strict=True)]
    require(len(prior) == 11760, "panel overlap")
    return {
        "prior_sha256": UNION,
        "union_sha256": digest(sorted(prior)),
        "distinct": len(prior),
        "system": SYSTEM,
        "ask": ASK,
        "aliases": ALIASES,
        "assignments": ASSIGNMENTS,
        "gold_bits": [b if s else a for s, a, b in ASSIGNMENTS],
        "width": max(len(ids) for panel in panels.values() for t in panel for ids in t["ids"]),
        "mask": "independent causal rows, pad 0 on right",
        "positions": "start + arange(width)",
        **panels,
    }
