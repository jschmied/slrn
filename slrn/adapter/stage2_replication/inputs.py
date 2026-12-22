"""One seed-93 draw with cumulative unordered key-set exclusions."""

from random import Random

import numpy as np
import torch

from ..bench import Renderer, require
from ..p3_load.inputs import metadata
from ..s1_data import counts, make_case
from ..stable_address.inputs import prepare
from ..stage2_fresh.inputs import COUNT, check, digest, exclusions, keyset
from ..stage2_intermediate.inputs import dev
from ..stage2_trace.protocol import SPACE


def prior_keys(fresh, inter):
    prior, sizes = exclusions()
    require(sizes == fresh["prior_counts"], "prior counts")
    for seed, expected, size in ((87, fresh, 9584), (90, inter, 10096)):
        group = dev(seed)
        require(
            len(prior) == size == expected["distinct_prior"]
            and digest(sorted(prior)) == expected["prior_sha256"]
            and check(group, prior) == expected["keysets_sha256"],
            "previous key-set drift",
        )
        prior.update(map(keyset, group))
    require(len(prior) == 10608, "missing exclusions")
    return prior


def build(tok, fresh, inter):
    renderer = Renderer(tok)
    require(renderer.encode(" ") == (SPACE,) and SPACE not in renderer.values, "space drift")
    (period,) = renderer.encode(".")
    require(
        digest(renderer.values) == inter["values_sha256"] == fresh["values_sha256"], "value drift"
    )
    prior = prior_keys(fresh, inter)
    group = dev(93)
    keys = check(group, prior)
    cases = [make_case(i, h, renderer.render(h), period) for i, h in enumerate(group)]
    Random(94).shuffle(cases)
    writers, meta = prepare(tok, cases)
    d = metadata(cases, torch.tensor(renderer.values))
    d["gold"] = d["values"][d["y"]]
    d["new_gold"] = d["values"][d["edited"]]
    d["donor"] = d["index"][np.arange(COUNT) ^ 1]
    stats = dict(
        counts(cases),
        writer=meta,
        keysets_sha256=keys,
        distinct_prior=len(prior),
        prior_sha256=digest(sorted(prior)),
        target_sha256=digest(
            {k: d[k].tolist() for k in ("index", "target", "gold", "new_gold", "permutation")}
        ),
        donor_sha256=digest(d["donor"].tolist()),
        values_sha256=digest(renderer.values),
    )
    return cases, writers, d, stats
