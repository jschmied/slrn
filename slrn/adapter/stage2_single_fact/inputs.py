"""Paired loads, fixed questions and one chronological replacement sequence."""

from dataclasses import dataclass, replace
from random import Random

from ..bench import FILLER, GAP, POOLS, QUESTION, RELATIONS, WORDS, Renderer, _draw, require, stem
from ..p3_load.inputs import derange, writer
from ..s1_data import Case, sample
from ..stable_address.inputs import WriteInput
from ..stage2_conditional.inputs import ledger
from ..stage2_fresh.inputs import digest, keyset

COUNT = 256
LOADS = (64, 32, 16)
STEPS = ("A", "B", "C", "restore")
PRIOR = "4130284d63eb66318cf09dd61d98141c3c2dee2aa28ce8e21f5c94c494c122b6"


@dataclass(frozen=True)
class Item:
    case: Case
    writer: WriteInput
    original_slots: tuple
    answers: tuple  # four token IDs on the changed query


def grow(h, n, i):
    require(n in (32, 64) and len(h.keys) * 2 == n, "invalid expansion")
    rng = Random(f"slrn-s2/101/grow/{n}/{i}")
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


def draw(i):
    h = _draw(16, i, "dev", Random(f"slrn-s2/101/dev/{i}"))
    a, b = h.labels[h.queries[h.change]], h.new
    c = Random(f"slrn-s2/101/C/{i}").choice([v for v in range(512) if v not in (a, b)])
    middle = grow(h, 32, i)
    return (h, middle, grow(middle, 64, i)), (a, b, c, a)


def sequence(item):
    case = item.case
    h, r = case.history, case.row
    slot = r.writes[h.queries[h.change]]
    ids = list(r.original)
    for t, value in enumerate(item.answers):
        if t:
            require(ids[slot] != value, "no edit")
            ids[slot] = value
        if t in (0, 1, 3):
            require(tuple(ids) == (r.edited if t == 1 else r.original), "write mismatch")
        yield tuple(ids)


def build(tok, fresh, inter, repl):
    seen = ledger(fresh, inter, repl)
    for i in range(7824, 8592):
        seen.add(keyset(sample("train", i)))
    require(len(seen) == 12272 and digest(sorted(seen)) == PRIOR, "ledger drift")
    r = Renderer(tok)
    require(digest(r.values) == repl["values_sha256"], "vocabulary drift")
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    require(len(wrapper) == 15, "wrapper drift")
    order = list(range(COUNT))
    Random(102).shuffle(order)
    panels = {n: [] for n in LOADS}
    manifest = {
        "prior": PRIOR,
        "order": order,
        "values": r.values,
        "loads": {str(n): [] for n in LOADS},
    }
    for i in order:
        group, labels = draw(i)
        answers = tuple(r.values[v] for v in labels)
        for h in group:
            ks = keyset(h)
            require(ks not in seen, "reused key set")
            seen.add(ks)
            n = len(ks)
            row = r.render(h)
            case = Case(i, h, row, derange(n, i))
            w = writer(r, case, wrapper, period)
            mapping = tuple(h.keys.index(k) for k in group[0].keys)
            target = h.queries[h.change]
            require(
                len(row.gap) == GAP
                and w.start == len(row.original) + GAP
                and target // (n // 4) == i % 4
                and sorted(q // (n // 4) for q in h.queries) == [0, 0, 1, 1, 2, 2, 3, 3]
                and tuple(mapping[q] for q in group[0].queries) == h.queries
                and tuple(h.labels[j] for j in mapping) == group[0].labels,
                "matching drift",
            )
            item = Item(case, w, mapping, answers)
            writes = list(sequence(item))
            # Verify C in its full write context and at the isolated answer boundary.
            text = r.header + "".join(
                (h.filler[j - 1] if j else "")
                + stem(*k)
                + " "
                + WORDS[labels[2] if j == target else h.labels[j]]
                + "."
                for j, k in enumerate(h.keys)
            )
            require(
                r.encode(text) == writes[2]
                and r.encode(QUESTION + r.tail + stem(*h.keys[target]) + " " + WORDS[labels[2]])
                == row.suffixes[h.change] + (answers[2],),
                "C token boundary",
            )
            panels[n].append(item)
            manifest["loads"][str(n)].append(
                {
                    "index": i,
                    "slots": mapping,
                    "answers": answers,
                    "target": h.queries,
                    "change": h.change,
                    "gold": [r.values[x] for x in row.targets],
                    "length": len(row.original),
                    "suffix_lengths": list(map(len, row.suffixes)),
                    "case": digest(repr(case)),
                    "writer": digest(repr(w)),
                    "tokens": digest(writes),
                }
            )
    manifest.update(union=digest(sorted(seen)), distinct=len(seen))
    require(len(seen) == 13040, "incomplete draw")
    return panels, manifest
