"""Stage 1 seed-one screen. No test or confirmation data access."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from .bench import COUNT, History, Rendered, Renderer, _draw, draw, prepare, require

BATCH = 16
CAP = 500_000
EXTENDED_CAP = 2_000_000
SEEDS = {"calibration": 60, "probe": 59, "train": 61, "donors": 64, "bootstrap": 65}


@dataclass(frozen=True)
class Case:
    index: int
    history: History
    row: Rendered
    permutation: tuple[int, ...]

    def wrong(self):
        ids = list(self.row.original)
        slots = self.row.writes
        for slot, donor in zip(slots, self.permutation, strict=True):
            ids[slot] = self.row.original[slots[donor]]
        return tuple(ids)

    def targets(self, variant):
        labels = list(self.row.targets)
        if variant == "edited":
            labels[self.row.change] = self.row.new
        if variant == "wrong":
            labels = [self.history.labels[self.permutation[q]] for q in self.history.queries]
        return labels


def make_case(index, history, row, period):
    require(
        all(p[j + 1] == period for j in row.writes for p in (row.original, row.edited)),
        "missing marker",
    )
    rng = Random(f"slrn-s1/wrong/{index}")
    perm = list(range(16))
    while any(i == j for i, j in enumerate(perm)):
        rng.shuffle(perm)
    return Case(index, history, row, tuple(perm))


def sample(split, i):
    require(split in ("calibration", "train", "probe"), "sealed split")
    return _draw(16, i, "train", Random(f"slrn-s1/{SEEDS[split]}/{i}"))


def batches(cases):
    require(len(cases) > 0 and len(cases) % BATCH == 0, "partial batch")
    for start in range(0, len(cases), BATCH):
        yield cases[start : start + BATCH]


def budgeted(generate, cap=CAP):
    rows = []
    used = 0
    while True:
        batch = [generate(i) for i in range(len(rows), len(rows) + BATCH)]
        cost = sum(len(c.row.original) for c in batch)
        if used + cost > cap:
            require(rows, "insufficient budget")
            return rows, cost
        rows.extend(batch)
        used += cost


def counts(cases):
    writes = [len(c.row.original) for c in cases]
    queries = [len(s) for c in cases for s in c.row.suffixes]
    return {
        "histories": len(cases),
        "labels": len(queries),
        "writes": sum(writes),
        "queries": sum(queries),
        "padded_writes": sum(BATCH * max(len(c.row.original) for c in b) for b in batches(cases)),
        "padded_queries": sum(
            BATCH * 8 * max(len(s) for c in b for s in c.row.suffixes) for b in batches(cases)
        ),
        "sha256": sha256(repr(cases).encode()).hexdigest(),
    }


def plan(tok, expected, cap=CAP):
    require(cap in (CAP, EXTENDED_CAP), "unregistered budget")
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    cells, values, digest = prepare(tok)
    require(digest == expected and values == renderer.values, "stage 0 data drift")
    dev = [make_case(i, draw(16, i), cells[16][i], period) for i in range(COUNT)]
    # Consecutive pairs after this one permutation are the donor and bootstrap units.
    Random(SEEDS["donors"]).shuffle(dev)

    def generate(split, i):
        h = sample(split, i)
        return make_case(i, h, renderer.render(h), period)

    train, excluded = budgeted(lambda i: generate("train", i), cap)
    sets = {
        "dev": dev,
        "train": train,
        "calibration": [generate("calibration", i) for i in range(64)],
        "probe": [generate("probe", i) for i in range(2 * BATCH)],
    }
    stats = {k: counts(v) for k, v in sets.items()}
    manifest = {
        "seeds": SEEDS,
        "data": stats,
        "values": values,
        "dev_sha256": digest,
        "batch": BATCH,
        "cap": cap,
        "next_batch_writes": excluded,
        "updates": len(train) // BATCH,
        "donor_order": [c.index for c in dev],
    }
    return sets, manifest
