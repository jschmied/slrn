"""Isolated full-load A-K cells between the two standard screening loads."""

from random import Random

import torch

from . import manifests
from .oracles import dictionary_oracle
from .synthetic import LAG_BINS, QUERY, TIME, WRITE, _events, _layout

SPLITS = {"A1": "far", "A-Near": "near"}
LOADS = (20, 24, 28)


def _sample(n, split, seed):
    # Same draws as generate_ak without extrapolation. Keep the pilot's pinned
    # generator and its accepted loads untouched.
    rng = Random(seed)
    keys = rng.sample(range(TIME), n)
    bindings = [(k, rng.randrange(256)) for k in keys]
    pairs, extra = _layout(rng, n, split, True)
    writes = dict(zip((*pairs.values(), *extra), bindings, strict=True))
    return _events(512, writes, pairs, split)


def cases(name, n, *, seed=92, count=1000):
    if name not in SPLITS or n not in LOADS or count < 1:
        raise ValueError("invalid intermediate A-K cell")
    split = SPLITS[name]
    for i in range(count):
        history = manifests._id(seed, "screening", name, n, split, i)
        yield manifests.Case(
            history, _sample(n, split, int(history, 16)), source=name, phase="screening"
        )


def validate(case, name, n, seed, index):
    """Check full load, recorded query order and labels against public events."""
    x = case.sample
    split = SPLITS[name]
    writes = (x.kind == WRITE).nonzero().flatten().tolist()
    queries = (x.kind == QUERY).nonzero().flatten().tolist()
    lo, hi = LAG_BINS[split]
    if (
        case.case_id != manifests._id(seed, "screening", name, n, split, index)
        or (case.source, case.phase, x.split) != (name, "screening", split)
        or case.intervention is not None
        or x.candidate_lags
        or x.random_lags
        or any(
            t.shape != (512,) or t.dtype != torch.long for t in (*x.public().values(), x.targets)
        )
        or len(writes) != n
        or len(queries) != 8
        or writes[-1] >= queries[0]
        or len(set(x.key[writes].tolist())) != n
        or len(set(x.key[queries].tolist())) != 8
        or queries != [q.position for q in x.queries]
        or not torch.equal(dictionary_oracle(x.public()), x.targets)
    ):
        raise ValueError(f"invalid {name} full-load history at N={n}, index {index}")
    for q in x.queries:
        if (
            not lo <= q.lag <= hi
            or q.load_at_query != n
            or q.write_position not in writes
            or x.key[q.position] != x.key[q.write_position]
            or q.intervening_writes != n - 1 - writes.index(q.write_position)
        ):
            raise ValueError("invalid intermediate query metadata")
