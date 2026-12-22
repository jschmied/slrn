"""Reconstruct the one registered draw and reject key-set reuse before scoring."""

import json
from hashlib import sha256
from random import Random

import numpy as np
import torch

from .. import bench
from ..bench import Renderer, _draw, require
from ..p3_load import inputs as load
from ..s1_data import counts, make_case, sample
from ..stable_address.inputs import prepare
from ..stage2.inputs import histories
from ..stage2_trace.protocol import SPACE

COUNT = 512
EXTENDED = 7568


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def keyset(h):
    result = tuple(sorted(h.keys))
    require(len(set(result)) == len(result), "duplicate fact key")
    return result


def exclusions():
    # The 500k Stage 1 train set is a prefix of the 2M set. Stage 2
    # reuses those train/calibration generators. Check that explicitly.
    seen = set()
    sizes = {}

    def include(label, group):
        keys = [keyset(h) for h in group]
        sizes[label] = len(keys)
        seen.update(keys)

    for n in bench.CELLS:
        include(f"stage0_{n}", (bench.draw(n, i) for i in range(bench.COUNT)))
    for n in load.LOADS:
        include(f"load_{n}", (load.draw(n, i) for i in range(load.COUNT)))
    for split, size in (("train", EXTENDED), ("calibration", 64), ("probe", 32)):
        include("stage1_" + split, (sample(split, i) for i in range(size)))
    for split, group in histories().items():
        if split != "dev":
            require(all(keyset(h) in seen for h in group), "missing prior prefix")
        include("stage2_" + split, group)
    return seen, sizes


def check(fresh, prior):
    keys = [keyset(h) for h in fresh]
    require(len(set(keys)) == len(keys) and prior.isdisjoint(keys), "history overlap")
    return digest(keys)


def build(tok):
    renderer = Renderer(tok)
    require(renderer.encode(" ") == (SPACE,) and SPACE not in renderer.values, "space drift")
    (period,) = renderer.encode(".")
    prior, sizes = exclusions()
    fresh = [_draw(16, i, "dev", Random(f"slrn-s2/87/dev/{i}")) for i in range(COUNT)]
    key_hash = check(fresh, prior)
    cases = [make_case(i, h, renderer.render(h), period) for i, h in enumerate(fresh)]
    Random(88).shuffle(cases)
    writers, meta = prepare(tok, cases)
    data = load.metadata(cases, torch.tensor(renderer.values))
    data["gold"] = data["values"][data["y"]]
    data["new_gold"] = data["values"][data["edited"]]
    data["donor"] = data["index"][np.arange(COUNT) ^ 1]
    stats = dict(
        counts(cases),
        writer=meta,
        keysets_sha256=key_hash,
        prior_counts=sizes,
        distinct_prior=len(prior),
        prior_sha256=digest(sorted(prior)),
        target_sha256=digest(
            {k: data[k].tolist() for k in ("index", "target", "gold", "new_gold", "permutation")}
        ),
        donor_sha256=digest(data["donor"].tolist()),
        values_sha256=digest(renderer.values),
    )
    return cases, writers, data, stats
