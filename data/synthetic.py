"""CPU event generators. Only Sample.public() is input to a model."""

from dataclasses import dataclass
from random import Random

import torch

FILLER, WRITE, QUERY = range(3)
TIME = 4095
IGNORE = -100
LOADS = (1, 2, 4, 8, 16, 32, 64, 128)
LAG_BINS = {
    "near": (1, 31),
    "boundary1": (32, 62),
    "boundary2": (63, 127),
    "far": (128, 255),
    "long": (256, 511),
}
OFFSETS = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224), "holdout": (144, 176, 208)}
TIME_QUERY_RANGE = (384, 511)
ANCHOR = 177
SPACINGS = (8, 16, 32)
SPACING_OFFSETS = frozenset({ANCHOR, *(ANCHOR + d * s for s in SPACINGS for d in (-1, 1))})


@dataclass(frozen=True)
class Query:
    position: int
    write_position: int
    load_at_query: int  # distinct keys, hence 1 for TIME even at N=128
    intervening_writes: int

    @property
    def lag(self) -> int:
        return self.position - self.write_position


@dataclass(frozen=True)
class Sample:
    kind: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    lag: torch.Tensor
    targets: torch.Tensor
    queries: tuple[Query, ...]
    split: str
    candidate_lags: tuple[int, ...] = ()
    random_lags: tuple[int, ...] = ()

    def public(self) -> dict[str, torch.Tensor]:
        return {"kind": self.kind, "key": self.key, "value": self.value, "lag": self.lag}

    @property
    def n_writes(self) -> int:
        return int((self.kind == WRITE).sum())


def _events(length, writes, questions, split, candidates=(), distractors=()):
    """writes maps position to (key, value), questions maps query to write."""
    # Filler has no payload in the four-field interface. Zero is also a
    # legitimate value at a WRITE, so masks always come from kind.
    kind, key, value, lag = torch.zeros((4, length), dtype=torch.long, device="cpu")
    targets = torch.full((length,), IGNORE, dtype=torch.long, device="cpu")
    for pos, (k, v) in writes.items():
        kind[pos], key[pos], value[pos] = WRITE, k, v
    queries = []
    for t, pos in sorted(questions.items()):
        k, v = writes[pos]
        kind[t], key[t], targets[t] = QUERY, k, v
        if k == TIME:
            lag[t] = t - pos
        load = len({key_id for p, (key_id, _) in writes.items() if p < t})
        queries.append(Query(t, pos, load, sum(pos < p < t for p in writes)))
    return Sample(
        kind,
        key,
        value,
        lag,
        targets,
        tuple(queries),
        split,
        tuple(sorted(candidates)),
        tuple(sorted(distractors)),
    )


def _layout(rng, n, lag_bin, full_load):
    """Sample disjoint pairs, straddling a random cut in full-load cells."""
    lo, hi = LAG_BINS[lag_bin]
    q = min(n, 8)
    cut = rng.randint(n, 512 - q) if full_load else None
    while True:
        used = set()
        pairs = {}
        for _ in range(q):
            # Reject collisions within the requested bin. Restart even the
            # cut if the partial placement leaves no room for another pair.
            for _ in range(64):
                d = rng.randint(lo, hi)
                left = max(0, cut - d) if full_load else 0
                right = min(cut - 1, 511 - d) if full_load else 511 - d
                w = rng.randint(left, right)
                if w not in used and w + d not in used:
                    used.update((w, w + d))
                    pairs[w + d] = w
                    break
            else:
                break
        if len(pairs) == q:
            available = [p for p in range(cut if full_load else 512) if p not in used]
            return pairs, rng.sample(available, n - q)
        if full_load:
            cut = rng.randint(n, 512 - q)


def generate_ak(
    n: int,
    *,
    seed: int,
    lag_bin: str = "far",
    full_load: bool = True,
    extrapolation: str | None = None,
) -> Sample:
    """A-K. Same seed aligns A1-H1 with the four extrapolation conditions."""
    if n not in LOADS or lag_bin not in LAG_BINS:
        raise ValueError("unknown A-K cell")
    if extrapolation is not None:
        if extrapolation not in ("A3-L", "A3-D", "A4-L", "A4-D"):
            raise ValueError("unknown extrapolation")
        if n != 16 or lag_bin != "far" or not full_load:
            raise ValueError("extrapolation requires the full-load A1-H1 cell")
    rng = Random(seed)
    keys = rng.sample(range(TIME), n)
    bindings = [(k, rng.randrange(256)) for k in keys]
    pairs, extra = _layout(rng, n, lag_bin, full_load)
    length = 512
    if extrapolation:
        length = 2048 if extrapolation.startswith("A3") else 8192
    prefix = length - 512
    questions = {t + prefix: w + prefix for t, w in pairs.items()}
    if extrapolation and extrapolation.endswith("-D"):
        # The new targets all fall in the prefix, clear of the distractors.
        for t in questions:
            while True:
                w = t - rng.randrange(length // 4, length // 2)
                if w not in questions.values():
                    questions[t] = w
                    break
    positions = [*questions.values(), *(p + prefix for p in extra)]
    writes = dict(zip(positions, bindings, strict=True))
    return _events(length, writes, questions, extrapolation or lag_bin)


def generate_at(
    n: int, *, seed: int, split: str = "seen", target_offset: int | None = None
) -> Sample:
    """A-T. Optional stratification conditions the symmetric draw on Δ."""
    if n not in LOADS or split not in OFFSETS:
        raise ValueError("unknown A-T cell")
    grid = OFFSETS[split]
    if target_offset is not None and target_offset not in grid:
        raise ValueError("offset outside split")
    rng = Random(seed)
    t = rng.randint(*TIME_QUERY_RANGE)
    m = min(n, 3)
    # Rejection conditions on the public lag only, never on a value or a
    # write's rank in time. Keep no private ordering of the chosen candidate.
    while True:
        candidates = rng.sample(grid, m)
        writes = {t - d: (TIME, rng.randrange(256)) for d in candidates}
        delta = rng.choice(candidates)
        if target_offset is None or delta == target_offset:
            break
    available = [d for d in range(1, t + 1) if d not in grid]
    random_lags = rng.sample(available, n - m)
    for d in random_lags:
        writes[t - d] = TIME, rng.randrange(256)
    return _events(512, writes, {t: t - delta}, split, candidates, random_lags)


def generate_spacing(
    s: int, *, seed: int, sign: int | None = None, anchor_target: bool | None = None
) -> Sample:
    if s not in SPACINGS or sign not in (None, -1, 1):
        raise ValueError("invalid spacing or sign")
    rng = Random(seed)
    t = rng.randint(*TIME_QUERY_RANGE)
    if sign is None:
        sign = rng.choice((-1, 1))
    other = ANCHOR + sign * s
    candidates = (ANCHOR, other)
    writes = {t - d: (TIME, rng.randrange(256)) for d in candidates}
    if anchor_target is None:
        anchor_target = rng.choice((True, False))
    delta = ANCHOR if anchor_target else other
    return _events(512, writes, {t: t - delta}, "spacing", candidates)


def change_offset(sample: Sample, delta: int) -> Sample:
    """Intervene on one valid public offset, leaving the history intact."""
    if delta not in sample.candidate_lags or delta == sample.queries[0].lag:
        raise ValueError("expected a different forced candidate")
    t = sample.queries[0].position
    writes = {
        t - d: (TIME, int(sample.value[t - d]))
        for d in (*sample.candidate_lags, *sample.random_lags)
    }
    return _events(
        512, writes, {t: t - delta}, sample.split, sample.candidate_lags, sample.random_lags
    )
