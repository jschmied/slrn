"""Preserve original slot order and map every retained token into its longer history."""

from dataclasses import replace
from random import Random

from ..bench import FILLER, POOLS, QUESTION, RELATIONS, WORDS, Renderer, _draw, require, stem
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_value_position import inputs as vp
from ..stage2_writer_position import inputs as wp

PRIOR = "0c81c153bca83488d5c68ebebedb7437512a0e7a50a7cdf18a61b3f345ee50cf"
COUNT = 256


def ledger(fresh, inter, repl, search, compass, previous):
    seen = wp.ledger(fresh, inter, repl, search, compass)
    for i in range(COUNT):
        short = _draw(16, i, "dev", Random(f"slrn-s2/109/dev/{i}"))
        mid = wp.grow(short, 32, i)
        seen.update(keyset(h) for h in (short, mid, wp.grow(mid, 64, i)))
    require(
        len(seen) == previous["distinct"] == 15152
        and digest(sorted(seen)) == previous["union"] == PRIOR,
        "prior ledger drift",
    )
    return seen


def extract(meta, j, length):
    """Retain the stem, original value and period with the common header."""
    h = meta["header"]
    a, d = meta["slots16"][j], meta["slots64"][j]
    short, long = meta["short"], meta["long"]
    require(length > 0 and a - length >= h and d - length >= h, "record boundary")
    row = tuple(short[:h]) + tuple(short[a - length : a + 2])
    require(
        len(row) == h + length + 2 and row == tuple(long[:h]) + tuple(long[d - length : d + 2]),
        "independent record drift",
    )
    return row


def independent(renderer, item, meta, wrapper):
    lengths = []
    records = []
    for j, (key, label) in enumerate(
        zip(item.case.history.keys, item.case.history.labels, strict=True)
    ):
        cue = stem(*key)
        ids = item.writer.sequences[j]
        require(ids == wrapper + renderer.encode(cue), "stem drift")
        length = len(ids) - len(wrapper)
        row = extract(meta, j, length)
        require(
            row == renderer.encode(renderer.header + cue + " " + WORDS[label] + ".")
            and row[-2] == renderer.values[label],
            "single record rendering",
        )
        lengths.append(length)
        records.append(row)
    require(
        len(records) == 16 and tuple(meta["short"][: len(records[0])]) == records[0],
        "first record drift",
    )
    meta.update(stem_lengths=lengths, independent=records)


def build(tok, fresh, inter, repl, search, compass, previous):
    seen = ledger(fresh, inter, repl, search, compass, previous)
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "vocabulary drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    order = list(range(COUNT))
    Random(113).shuffle(order)
    cases = []
    data = []
    for i in order:
        small = _draw(16, i, "dev", Random(f"slrn-s2/112/dev/{i}"))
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
        independent(r, pair[0], meta, wrapper)
        cases.append(pair[0])
        data.append(meta)
    require(len(seen) == 15920, "incomplete ledger")
    return cases, {
        "prior": PRIOR,
        "union": digest(sorted(seen)),
        "distinct": len(seen),
        "order": order,
        "values": r.values,
        "items": data,
    }


# Preserve #91 growth with only the registered seed component changed.
def grow(h, n, i):
    require(n in (32, 64) and len(h.keys) * 2 == n, "invalid expansion")
    rng = Random(f"slrn-s2/112/grow/{n}/{i}")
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
