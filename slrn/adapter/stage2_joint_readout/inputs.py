"""One train-only fit panel and one isolated development panel."""

from random import Random

import numpy as np

from ..bench import GAP, QUESTION, Renderer, _draw, require
from ..p3_load.inputs import derange, writer
from ..s1_data import Case
from ..stage2_fresh.inputs import digest, keyset
from ..stage2_independent_writer.inputs import independent
from ..stage2_readout_fit.inputs import ledger as previous_ledger
from ..stage2_readout_fit.inputs import short_only, split_audit
from ..stage2_value_position.inputs import Item

PRIOR = "43dcd37326a7d7a9a7dd8224304c31e61056fdd62d4ce064c557da391b26ed61"
COUNTS = {"train": 256, "dev": 512}


def ledger(*prior):
    seen = previous_ledger(*prior[:-1])
    for split, seed in (("train", 128), ("dev", 129)):
        for i in range(256):
            seen.add(keyset(_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))))
    require(
        len(seen) == prior[-1]["distinct"] == 17488
        and digest(sorted(seen)) == prior[-1]["union"] == PRIOR,
        "readout ledger drift",
    )
    return seen


def assignment(rows):
    """True selects the contextual signal. Reversal balances each question."""
    targets = np.asarray([x["target"] for x in rows]).reshape(16, 16, 8)
    require(((targets >= 0) & (targets < 16)).all(), "invalid target")
    base = np.zeros(targets.shape, dtype=bool)
    for b in range(16):
        for q in range(4):
            order = list(range(16))
            Random(f"slrn-s2/136/{b}/{q}").shuffle(order)
            for rank, i in enumerate(order):
                pair = np.flatnonzero(targets[b, i] // 4 == q)
                require(len(pair) == 2, "bad quarter")
                base[b, i, pair[int(rank >= 8)]] = True
    masks = np.concatenate([base, ~base, base, ~base])
    require(
        (masks.sum((1, 2)) == 64).all()
        and (masks.sum(2) == 4).all()
        and (masks.reshape(4, 16, 16, 8).sum(0) == 2).all(),
        "assignment drift",
    )
    return masks


def build(tok, *prior):
    seen = ledger(*prior)
    r = Renderer(tok)
    require(digest(r.values) == prior[2]["values_sha256"] and GAP == 512, "vocabulary or gap drift")
    header = len(r.encode(r.header))
    wrapper = r.encode(QUESTION + r.tail)
    (period,) = r.encode(".")
    panels = {}
    manifest = {"prior": PRIOR, "values": r.values}
    for split, seed in (("train", 133), ("dev", 134)):
        order = list(range(COUNTS[split]))
        if split == "dev":
            Random(135).shuffle(order)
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
    require(len(seen) == 18256, "incomplete ledger")
    manifest.update(
        assignment=assignment(manifest["train"]).tolist(),
        split_audit=split_audit(manifest["train"], manifest["dev"]),
        distinct=len(seen),
        union=digest(sorted(seen)),
    )
    return panels, manifest
