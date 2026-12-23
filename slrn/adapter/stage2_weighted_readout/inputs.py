"""One train-only fit panel and one isolated development panel."""

from random import Random

from ..bench import GAP, QUESTION, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_independent_writer.inputs import independent
from ..stage2_paired_readout.inputs import ledger as previous_ledger
from ..stage2_readout_fit.inputs import short_only, split_audit
from ..stage2_value_position.inputs import Item

PRIOR = "de303ee165f797ecf3b36e867821caadc1c5a150821e4a8c37fd777deac30365"
COUNTS = {"train": 256, "dev": 512}


def ledger(*prior):
    seen = previous_ledger(*prior[:-1])
    for split, seed in (("train", 139), ("dev", 140)):
        for i in range(COUNTS[split]):
            seen.add(keyset(_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))))
    require(
        len(seen) == prior[-1]["distinct"] == 19024
        and digest(sorted(seen)) == prior[-1]["union"] == PRIOR,
        "readout ledger drift",
    )
    return seen


def build(tok, *prior):
    seen = ledger(*prior)
    r = Renderer(tok)
    require(digest(r.values) == prior[2]["values_sha256"] and GAP == 512, "vocabulary or gap drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    panels = {}
    manifest = {"prior": PRIOR, "values": r.values}
    for split, seed in (("train", 143), ("dev", 144)):
        order = list(range(COUNTS[split]))
        if split == "dev":
            Random(145).shuffle(order)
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
    require(len(seen) == 19792, "incomplete ledger")
    manifest.update(
        split_audit=split_audit(manifest["train"], manifest["dev"]),
        distinct=len(seen),
        union=digest(sorted(seen)),
    )
    return panels, manifest
