"""Original-only matched questions. Reserve 32-row keys without rendering them."""

from dataclasses import dataclass, replace
from random import Random

from ..bench import FILLER, GAP, POOLS, QUESTION, RELATIONS, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case, sample
from ..stable_address.inputs import WriteInput
from ..stage2_conditional.inputs import ledger
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_single_fact import inputs as prior

COUNT = 256
LOADS = (16, 64)
UNION = "6063e26a6197f8e98c7072f444c6fad395df7f91b7c8cf87caa0901388b42ba4"


@dataclass(frozen=True)
class Item:
    case: Case
    writer: WriteInput
    original_slots: tuple


# Preserve the pinned #87 module. Only the growth seed changes.
def grow(h, n, i):
    require(n in (32, 64) and len(h.keys) * 2 == n, "invalid expansion")
    rng = Random(f"slrn-s2/104/grow/{n}/{i}")
    syllables = [c + v for c in POOLS["dev"] for v in "aeiou"]
    used = {w for name, _ in h.keys for w in name.split()}
    pool = [a.title() + b for a in syllables for b in syllables]
    words = rng.sample([w for w in pool if w not in used], n // 2)
    old = {r for _, r in h.keys}
    deck = rng.sample([r for r in RELATIONS if n == 64 or r not in old], n // 4)
    extra = []
    for j in range(0, n // 2, 4):
        for k in (j, j + 2):
            extra.extend((" ".join(words[k : k + 2]), r) for r in deck[j // 2 : j // 2 + 2])
    rng.shuffle(extra)
    added = iter([(key, rng.randrange(512), None) for key in extra])
    keep = {base + x for base in range(0, n, n // 4) for x in rng.sample(range(n // 4), n // 8)}
    prior = iter(zip(h.keys, h.labels, (None, *h.filler), strict=True))
    rows = [next(prior if j in keep else added) for j in range(n)]
    keys, labels, fills = zip(*rows, strict=True)
    return replace(
        h,
        keys=keys,
        labels=labels,
        queries=tuple(keys.index(h.keys[q]) for q in h.queries),
        filler=tuple(f or rng.choice(FILLER) for f in fills[1:]),
    )


def exclusions(fresh, inter, repl):
    seen = ledger(fresh, inter, repl)
    seen.update(keyset(sample("train", i)) for i in range(7824, 8592))
    require(len(seen) == 12272 and digest(sorted(seen)) == prior.PRIOR, "#86 ledger drift")
    for i in range(prior.COUNT):
        seen.update(keyset(h) for h in prior.draw(i)[0])
    require(len(seen) == 13040 and digest(sorted(seen)) == UNION, "#87 ledger drift")
    return seen


def metadata(pair, values):
    a, d = pair
    short, long = a.case, d.case
    mapping = d.original_slots
    require(
        short.index == long.index
        and short.row.suffixes == long.row.suffixes
        and short.row.targets == long.row.targets
        and len(mapping) == 16
        and tuple(long.history.keys[j] for j in mapping) == short.history.keys
        and tuple(long.history.labels[j] for j in mapping) == short.history.labels
        and tuple(mapping[j] for j in short.history.queries) == long.history.queries,
        "unmatched question or background",
    )
    result = {
        "index": short.index,
        "slots": mapping,
        "suffixes": short.row.suffixes,
        "gold": [values[j] for j in short.row.targets],
    }
    for n, item in zip(LOADS, pair, strict=True):
        c, w = item.case, item.writer
        target = c.history.queries
        require(
            len(c.history.keys) == len(w.sequences) == n
            and len(c.row.gap) == GAP
            and w.start == len(c.row.original) + GAP
            and tuple(w.sequences[j] for j in target) == c.row.suffixes
            and sorted(j // (n // 4) for j in target) == [0, 0, 1, 1, 2, 2, 3, 3]
            and [j // (n // 4) for j in target] == [j // 4 for j in short.history.queries],
            "load layout drift",
        )
        result[str(n)] = {
            "target": target,
            "start": w.start,
            "case": digest(repr(c)),
            "writer": digest(repr(w)),
            "write": digest(c.row.original),
        }
    return result


def build(tok, fresh, inter, repl):
    seen = exclusions(fresh, inter, repl)
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "vocabulary drift")
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    require(len(wrapper) == 15, "wrapper drift")
    order = list(range(COUNT))
    Random(105).shuffle(order)
    pairs = []
    for i in order:
        small = _draw(16, i, "dev", Random(f"slrn-s2/104/dev/{i}"))
        mid = grow(small, 32, i)
        large = grow(mid, 64, i)
        for h in (small, mid, large):
            ks = keyset(h)
            require(ks not in seen, "reused key set")
            seen.add(ks)
        items = []
        for h in (small, large):
            c = Case(i, h, r.render(h), derange(len(h.keys), i))
            w = writer(r, c, wrapper, period)
            items.append(Item(c, w, tuple(h.keys.index(k) for k in small.keys)))
        pairs.append(tuple(items))
    require(len(seen) == 13808, "incomplete union")
    return pairs, {
        "prior": UNION,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "order": order,
        "values": r.values,
        "pairs": [metadata(pair, r.values) for pair in pairs],
    }
