"""Fresh development histories and isolated, answer-independent writer plans."""

from hashlib import sha256
from random import Random

import numpy as np

from ..bench import FILLER, GAP, POOLS, QUESTION, RELATIONS, History, Renderer, require, stem
from ..s1_data import Case, counts
from ..stable_address.inputs import WriteInput

LOADS = (16, 32, 64, 96, 128)
COUNT = 128
SEED = 84


def rng_for(task, n, index):
    return Random(f"slrn-p3-load/{SEED}/{task}/{n}/{index}")


def draw(n, index):
    require(n in LOADS and 0 <= index < COUNT, "outside load grid")
    rng = rng_for("history", n, index)
    syllables = [c + v for c in POOLS["dev"] for v in "aeiou"]
    words = rng.sample([a.title() + b for a in syllables for b in syllables], n)
    keys = []
    for i in range(0, n, 4):
        if i % 32 == 0:
            deck = rng.sample(RELATIONS, len(RELATIONS))
        start = i % 32 // 2
        for j in (i, i + 2):
            name = " ".join(words[j : j + 2])
            keys.extend((name, k) for k in deck[start : start + 2])
    rng.shuffle(keys)
    queries = []
    for i in range(0, n, n // 4):
        queries.extend(rng.sample(range(i, i + n // 4), 2))
    rng.shuffle(queries)
    change = rng.choice([j for j, q in enumerate(queries) if q // (n // 4) == index % 4])
    labels = tuple(rng.randrange(512) for _ in keys)
    new = (labels[queries[change]] + rng.randrange(1, 512)) % 512
    return History(
        tuple(keys),
        labels,
        tuple(queries),
        change,
        new,
        tuple(rng.choices(FILLER, k=n - 1)),
        "".join(rng.choices(FILLER, k=GAP // 4)),
    )


def derange(n, index):
    rng = rng_for("wrong", n, index)
    perm = list(range(n))
    while any(i == j for i, j in enumerate(perm)):
        rng.shuffle(perm)
    return tuple(perm)


def writer(renderer, c, wrapper, period):
    row = c.row
    seq = []
    variants = (row.original, row.edited, c.wrong())
    for slot, key in zip(row.writes, c.history.keys, strict=True):
        cue = renderer.encode(stem(*key))
        require(
            all(p[slot + 1] == period and p[slot - len(cue) : slot] == cue for p in variants),
            "writer boundary",
        )
        seq.append(wrapper + cue)
    require(tuple(seq[i] for i in c.history.queries) == row.suffixes, "isolated query drift")
    return WriteInput(len(row.original) + len(row.gap), tuple(seq))


def build(renderer, n):
    wrapper = renderer.encode(QUESTION + renderer.tail)
    require(len(wrapper) == 15, "wrapper drift")
    (period,) = renderer.encode(".")
    cases = []
    for i in range(COUNT):
        h = draw(n, i)
        cases.append(Case(i, h, renderer.render(h), derange(n, i)))
    rng_for("pairs", n, 0).shuffle(cases)
    writers = [writer(renderer, c, wrapper, period) for c in cases]
    stats = counts(cases)
    stats.update(
        writer_sha256=sha256(repr(writers).encode()).hexdigest(),
        max_write=max(len(c.row.original) for c in cases),
        max_context=max(w.start + len(s) + 1 for w in writers for s in w.sequences),
        address_positions=sum(len(s) for w in writers for s in w.sequences),
    )
    return cases, writers, stats


def plan(tok, values):
    renderer = Renderer(tok)
    require(renderer.values == values, "vocabulary drift")
    return {n: build(renderer, n) for n in LOADS}


def metadata(cases, values):
    return {
        k: np.asarray(v)
        for k, v in {
            "values": values.cpu().numpy(),
            "index": [c.index for c in cases],
            "target": [c.history.queries for c in cases],
            "change": [c.row.change for c in cases],
            "labels": [c.history.labels for c in cases],
            "permutation": [c.permutation for c in cases],
            "relation": [[RELATIONS.index(key[1]) for key in c.history.keys] for c in cases],
            "y": [c.targets("original") for c in cases],
            "edited": [c.targets("edited") for c in cases],
            "z": [c.targets("wrong") for c in cases],
        }.items()
    }
