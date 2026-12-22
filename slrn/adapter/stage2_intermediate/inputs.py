"""One registered draw. Exclude every previous key set including #79."""

from random import Random

import numpy as np
import torch

from ..bench import Renderer, _draw, require
from ..p3_load.inputs import metadata
from ..s1_data import counts, make_case, sample
from ..stable_address.inputs import prepare
from ..stage2_fresh.inputs import COUNT, check, digest, exclusions, keyset
from ..stage2_trace.protocol import SPACE


def dev(seed):
    return [_draw(16, i, "dev", Random(f"slrn-s2/{seed}/dev/{i}")) for i in range(COUNT)]


def build(tok, previous):
    renderer = Renderer(tok)
    require(renderer.encode(" ") == (SPACE,) and SPACE not in renderer.values, "space drift")
    (period,) = renderer.encode(".")
    prior, sizes = exclusions()
    old = dev(87)
    require(
        len(prior) == 9584
        and sizes == previous["prior_counts"]
        and digest(sorted(prior)) == previous["prior_sha256"]
        and check(old, prior) == previous["keysets_sha256"]
        and digest(renderer.values) == previous["values_sha256"],
        "previous draw drift",
    )
    prior.update(map(keyset, old))
    require(len(prior) == 10096, "incomplete exclusions")
    fresh = dev(90)
    keys = check(fresh, prior)

    def cases(group):
        return [make_case(i, h, renderer.render(h), period) for i, h in enumerate(group)]

    train = cases(sample("train", i) for i in range(COUNT))
    development = cases(fresh)
    Random(91).shuffle(development)
    sets, stats = {}, {}
    for name, group in (("train", train), ("dev", development)):
        writers, meta = prepare(tok, group)
        sets[name] = group, writers
        stats[name] = dict(counts(group), writer=meta)
    d = metadata(development, torch.tensor(renderer.values))
    d["gold"] = d["values"][d["y"]]
    d["new_gold"] = d["values"][d["edited"]]
    d["donor"] = d["index"][np.arange(COUNT) ^ 1]
    stats.update(
        keysets_sha256=keys,
        distinct_prior=len(prior),
        prior_sha256=digest(sorted(prior)),
        target_sha256=digest(
            {k: d[k].tolist() for k in ("index", "target", "gold", "new_gold", "permutation")}
        ),
        donor_sha256=digest(d["donor"].tolist()),
        values_sha256=digest(renderer.values),
    )
    return sets, d, stats
