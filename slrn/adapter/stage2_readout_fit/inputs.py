"""One train-only fit panel and one isolated development panel."""

from random import Random

from ..bench import GAP, POOLS, QUESTION, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_decomposition import inputs as dc
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_independent_writer.inputs import independent
from ..stage2_value_position.inputs import Item

COUNT = 256
PRIOR = "6c5bbbf4e7ea44739026fd93ce90d6a19da7b8e460ae483216b602f1824882cc"


def ledger(*prior):
    seen = dc.ledger(*prior[:-1])
    for i in range(48):
        seen.add(keyset(_draw(16, i, "dev", Random(f"slrn-s2/123/dev/{i}"))))
    require(
        len(seen) == prior[-1]["distinct"] == 16976
        and digest(sorted(seen)) == prior[-1]["union"] == PRIOR,
        "component ledger drift",
    )
    return seen


def short_only(x):
    # The independent writer checks a second sequence and uses its length
    # for padding. Here both views point to the same short write.
    return {**x, "long": x["short"], "slots64": x["slots16"]}


def split_audit(train, dev):
    def sets(rows):
        return {
            "names": {n for x in rows for n, _ in x["keys"]},
            "keys": {tuple(k) for x in rows for k in x["keys"]},
            "stems": {tuple(v[x["header"] : -2]) for x in rows for v in x["independent"]},
            "records": {tuple(v) for x in rows for v in x["independent"]},
            "questions": {tuple(v) for x in rows for v in x["suffixes"]},
            "labels": {v[-2] for x in rows for v in x["independent"]},
            "queried_labels": {y for x in rows for y in x["gold"]},
        }

    a, b = sets(train), sets(dev)
    counts = {k: {"train": len(v), "dev": len(b[k]), "shared": len(v & b[k])} for k, v in a.items()}
    require(
        set(POOLS["train"]).isdisjoint(POOLS["dev"])
        and all(
            counts[k]["shared"] == 0 for k in ("names", "keys", "stems", "records", "questions")
        ),
        "fit/evaluation overlap",
    )
    return counts


def build(tok, *prior):
    seen = ledger(*prior)
    r = Renderer(tok)
    require(digest(r.values) == prior[2]["values_sha256"] and GAP == 512, "vocabulary or gap drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    panels = {}
    manifest = {"prior": PRIOR, "values": r.values}
    for split, seed in (("train", 128), ("dev", 129)):
        order = list(range(COUNT))
        if split == "dev":
            Random(130).shuffle(order)
        rows = []
        cases = []
        for i in order:
            h = _draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))
            require(keyset(h) not in seen, "background overlap")
            seen.add(keyset(h))
            c = Case(i, h, r.render(h), derange(16, i))
            w = writer(r, c, wrapper, period)
            item = Item(c, w, tuple(range(16)))
            require(
                w.start == len(c.row.original) + GAP
                and sorted(j // 4 for j in h.queries) == [0, 0, 1, 1, 2, 2, 3, 3]
                and c.row.original[:header] == r.encode(r.header),
                "write layout",
            )
            meta = short_only(
                {
                    "split": split,
                    "index": i,
                    "keys": h.keys,
                    "header": header,
                    "short": c.row.original,
                    "slots16": c.row.writes,
                    "target": h.queries,
                    "suffixes": c.row.suffixes,
                    "gold": [r.values[j] for j in c.row.targets],
                    "start": w.start,
                    "writer": w.sequences,
                }
            )
            independent(r, item, meta, wrapper)
            del meta["long"], meta["slots64"]
            cases.append(item)
            rows.append(meta)
        manifest[split] = rows
        panels[split] = cases
    require(len(seen) == 17488, "incomplete ledger")
    manifest.update(
        split_audit=split_audit(manifest["train"], manifest["dev"]),
        distinct=len(seen),
        union=digest(sorted(seen)),
    )
    return panels, manifest
