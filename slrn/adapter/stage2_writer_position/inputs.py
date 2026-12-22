"""Preserve original slot order and map every retained token into its longer history."""

import itertools
from dataclasses import replace
from random import Random

from ..bench import FILLER, POOLS, QUESTION, RELATIONS, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_value_position import inputs as vp

PRIOR = "9905c14e6e4ad4d8649204185f4090dae1fd2497b1db7576b055069445e12aa8"
COUNT = 256


def ledger(fresh, inter, repl, search, compass):
    seen = vp.exclusions(fresh, inter, repl)
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/104/dev/{i}"))
        m = vp.grow(h, 32, i)
        seen.update(keyset(x) for x in (h, m, vp.grow(m, 64, i)))
    for manifest in (search, compass):
        require(digest(sorted(seen)) == manifest["prior"], "prior drift")
        for panel in manifest["panels"]:
            seen.update(tuple(sorted(map(tuple, c["keys"]))) for c in panel["cases"])
        require(digest(sorted(seen)) == manifest["union"], "panel drift")
    require(len(seen) == 14384 and digest(sorted(seen)) == PRIOR, "ledger drift")
    return seen


def align(short, long, slots, header):
    a, d = short.original, long.original
    require(
        len(a) < len(d) and 0 < header <= short.writes[0] and len(slots) == len(short.writes),
        "invalid lengths",
    )
    mapping = list(range(header))
    mapped = [long.writes[i] for i in slots]
    for u, v in zip(short.writes, mapped, strict=True):
        mapping.extend(range(v + len(mapping) - u, v + 2))
    require(
        len(mapping) == len(a)
        and all(j < k for j, k in itertools.pairwise(mapping))
        and tuple(d[j] for j in mapping) == tuple(a)
        and [mapping[u] for u in short.writes] == mapped,
        "retained token alignment",
    )
    return tuple(mapping)


def build(tok, fresh, inter, repl, search, compass):
    seen = ledger(fresh, inter, repl, search, compass)
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "vocabulary drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    order = list(range(COUNT))
    Random(110).shuffle(order)
    cases = []
    data = []
    for i in order:
        small = _draw(16, i, "dev", Random(f"slrn-s2/109/dev/{i}"))
        mid = grow(small, 32, i)
        large = grow(mid, 64, i)
        for h in (small, mid, large):
            require(keyset(h) not in seen, "background overlap")
            seen.add(keyset(h))
        pair = []
        for h in (small, large):
            c = Case(i, h, r.render(h), derange(len(h.keys), i))
            pair.append(
                vp.Item(
                    c, writer(r, c, wrapper, period), tuple(h.keys.index(k) for k in small.keys)
                )
            )
        meta = vp.metadata(pair, r.values)
        short, long = (v.case.row for v in pair)
        pos = align(short, long, meta["slots"], header)
        require(short.original[:header] == r.encode(r.header), "header drift")
        meta.update(
            short=short.original,
            long=long.original,
            slots16=short.writes,
            slots64=[long.writes[j] for j in meta["slots"]],
            positions=pos,
            header=header,
        )
        cases.append(pair[0])
        data.append(meta)
    require(len(seen) == 15152, "incomplete ledger")
    return cases, {
        "prior": PRIOR,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "order": order,
        "values": r.values,
        "items": data,
    }


# Preserve #88 growth with only the registered seed component changed.
def grow(h, n, i):
    require(n in (32, 64) and len(h.keys) * 2 == n, "invalid expansion")
    rng = Random(f"slrn-s2/109/grow/{n}/{i}")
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
