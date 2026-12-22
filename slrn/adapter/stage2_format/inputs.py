"""Frozen panel definitions for F. Only training fixtures reach the scorer."""

from random import Random

from ..bench import GAP, WORDS, Renderer, _draw, require, stem
from ..s1_data import sample
from ..stage2_composition.inputs import ASK, NO, PAIRS, SYSTEM, YES, comparison, roles
from ..stage2_fresh.inputs import EXTENDED, check, digest, keyset
from ..stage2_replication.inputs import dev, prior_keys

COUNT = 128
PRIOR = "4e52aacaca9a0d9dd7a2bea11bea77a67fc91784df057ce46770a9a0bdbc3ae5"
FORMS = ("Y0", "S0", "R0", "Y4", "S4", "R4")
LABELS = {"Y": (YES, NO), "S": (25739, 33396), "R": (NO, YES)}
ANSWERS = {"Y": ("Yes", "No"), "S": ("Same", "Different"), "R": ("No", "Yes")}


def template(form):
    require(form in FORMS, "unknown format")
    a, b = ANSWERS[form[0]]
    system, ask = SYSTEM, ASK
    if form.startswith("R"):
        system = system.replace("the same code word", "different code words")
        ask = ask.replace("the same code word", "different code words")
    elif form.startswith("S"):
        system = system.replace("Yes or No", "Same or Different")
    demos = ""
    if form.endswith("4"):
        demos = (
            f"Examples:\nalpha, alpha -> {a}\nalpha, beta -> {b}\n"
            f"beta, alpha -> {b}\nbeta, beta -> {a}\n\n"
        )
    return system, ask, demos


def render(r, form, stems, words):
    system, ask, demos = template(form)
    x, y = stems
    u, v = words
    first = demos + "First record:"
    second = "\nSecond record:"
    user = first + x + u + second + y + v + ask
    chat = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "Answer:"},
    ]
    start = "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n"
    text = start + user + r.tail
    ids = r.encode(text)
    require(
        r.tok.apply_chat_template(chat, tokenize=False, continue_final_message=True) == text
        and ids
        == sum((r.encode(s) for s in (start + first, x, u, second, y, v, ask + r.tail)), ()),
        "chat boundary drift",
    )
    for label, token in zip(ANSWERS[form[0]], LABELS[form[0]], strict=True):
        require(r.encode(text + " " + label) == ids + (token,), "answer boundary drift")
    return ids


def background(r, i, h):
    slots, codes = roles(i, h)
    reverse = bool(i // 2 % 2)
    order = slots[::-1] if reverse else slots
    stems = tuple(stem(*h.keys[j]) for j in order)
    row = r.render(h)
    start = len(row.original) + len(row.gap)
    require(
        len(row.gap) == GAP == 512 and (slots[0] > slots[1]) == bool(i % 2),
        "positions or order drift",
    )
    prompts = {f: [] for f in FORMS}
    for pair in PAIRS:
        words = tuple(" " + WORDS[codes[j]] for j in pair)
        if reverse:
            words = words[::-1]
        for form in FORMS:
            prompts[form].append(render(r, form, stems, words))
        require(prompts["Y0"][-1] == comparison(r, stems, words, False)[0], "baseline drift")
    require(
        all(len(set(map(len, rows))) == 1 and len(set(rows)) == 4 for rows in prompts.values()),
        "quartet drift",
    )
    return {
        "index": i,
        "slots": slots,
        "cue_order": order,
        "codes": codes,
        "start": start,
        "history_sha256": digest([h.keys, h.labels, row.original, row.gap]),
        "ids": prompts,
    }


def build(tok, fresh, inter, repl):
    prior = prior_keys(fresh, inter)
    old = dev(93)
    require(
        check(old, prior) == repl["keysets_sha256"]
        and digest(sorted(prior)) == repl["prior_sha256"],
        "replication drift",
    )
    prior.update(map(keyset, old))
    pilot = [_draw(16, i, "dev", Random(f"slrn-s2/96/dev/{i}")) for i in range(COUNT)]
    check(pilot, prior)
    prior.update(map(keyset, pilot))
    require(len(prior) == 11248 and digest(sorted(prior)) == PRIOR, "prior drift")
    require(EXTENDED == 7568 and not {"alpha", "beta"}.intersection(WORDS), "fixture drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "code list drift")
    fixtures = [background(r, i, sample("train", i)) for i in range(16)]
    panels = []
    for offset in (EXTENDED, EXTENDED + COUNT):
        indices = range(offset, offset + COUNT)
        histories = [sample("train", i) for i in indices]
        check(histories, prior)
        prior.update(map(keyset, histories))
        panels.append([background(r, i, h) for i, h in zip(indices, histories, strict=True)])
    require(len(prior) == 11504, "training key-set overlap")
    width = max(
        len(row)
        for c in fixtures + panels[0] + panels[1]
        for rows in c["ids"].values()
        for row in rows
    )
    # Right padding is always after the scored position. All rows use the same causal triangle.
    return {
        "prior_sha256": PRIOR,
        "union_sha256": digest(sorted(prior)),
        "distinct": len(prior),
        "templates": {f: template(f) for f in FORMS},
        "labels": LABELS,
        "assignments": PAIRS,
        "width": width,
        "mask": "independent causal rows, pad 0 on right",
        "positions": "start + arange(width)",
        "donors": [],
        "preflight": fixtures,
        "screen": panels[0],
        "validation": panels[1],
    }
