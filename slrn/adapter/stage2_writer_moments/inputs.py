"""Preserve original slot order and map every retained token into its longer history."""

from dataclasses import replace
from random import Random

from ..bench import FILLER, POOLS, QUESTION, RELATIONS, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_independent_writer import inputs as iw
from ..stage2_value_position import inputs as vp
from ..stage2_writer_position import inputs as wp

PRIOR = "ae491a1b0c109270d046fc33405dba9f5e5ff88b8f6d1075d5f7ed941218f203"
COUNT = 256
CAL_COUNT = 64


def ledger(fresh, inter, repl, search, compass, previous, independent):
    seen = iw.ledger(fresh, inter, repl, search, compass, previous)
    for i in range(COUNT):
        short = _draw(16, i, "dev", Random(f"slrn-s2/112/dev/{i}"))
        mid = iw.grow(short, 32, i)
        seen.update(keyset(h) for h in (short, mid, iw.grow(mid, 64, i)))
    require(
        len(seen) == independent["distinct"] == 15920
        and digest(sorted(seen)) == independent["union"] == PRIOR,
        "independent ledger drift",
    )
    return seen


def overlap(cal, scored):
    def records(items, stop):
        return {tuple(row[x["header"] : stop]) for x in items for row in x["independent"]}

    return {
        key: len(records(cal, end) & records(scored, end))
        for key, end in (("stems", -2), ("records", -1))
    }


def build(tok, fresh, inter, repl, search, compass, previous, independent):
    seen = ledger(fresh, inter, repl, search, compass, previous, independent)
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "vocabulary drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    order = list(range(CAL_COUNT, CAL_COUNT + COUNT))
    Random(116).shuffle(order)
    cases = []
    data = []
    for i in [*range(CAL_COUNT), *order]:
        small = _draw(16, i, "dev", Random(f"slrn-s2/115/dev/{i}"))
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
        pos = wp.align(short, long, meta["slots"], header)
        require(short.original[:header] == r.encode(r.header), "header drift")
        meta.update(
            short=short.original,
            long=long.original,
            slots16=short.writes,
            slots64=[long.writes[j] for j in meta["slots"]],
            positions=pos,
            header=header,
        )
        iw.independent(r, pair[0], meta, wrapper)
        cases.append(pair[0])
        data.append(meta)
    require(len(seen) == 16880, "incomplete ledger")
    return cases[CAL_COUNT:], {
        "prior": PRIOR,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "order": order,
        "values": r.values,
        "calibration": data[:CAL_COUNT],
        "items": data[CAL_COUNT:],
        "overlap": overlap(data[:CAL_COUNT], data[CAL_COUNT:]),
    }


# Preserve #92 growth with only the registered seed component changed.
def grow(h, n, i):
    require(n in (32, 64) and len(h.keys) * 2 == n, "invalid expansion")
    rng = Random(f"slrn-s2/115/grow/{n}/{i}")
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
