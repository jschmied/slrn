"""One synchronized training-only cost check, then at most two dev phases."""

import hashlib
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..lm_read.experiment import frozen
from ..s1_data import batches
from ..stage0 import save, sha
from ..stage2_intermediate.experiment import store
from .inference import compare, references
from .metrics import recount, reference_report


def fingerprint(model, heads, probes):
    versions = frozen(model, heads, probes)
    digest = hashlib.sha256()

    def update(x):
        if isinstance(x, dict):
            for value in x.values():
                update(value)
        else:
            digest.update(
                memoryview(
                    x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
                ).cast("B")
            )

    for module in (model, *heads.values()):
        for tensor in module.parameters():
            update(tensor)
    update(probes)
    return versions, digest.hexdigest()


def budget(seconds, remaining):
    projected = 1.25 * (8 * seconds + 30)
    return {
        "training_batch_s": seconds,
        "with_margin_s": projected,
        "remaining_s": remaining,
        "admitted": projected <= remaining,
    }


def collect(out, phase):
    parts = []
    for j in range(8):
        with np.load(out / f"{phase}-{j}.npz", allow_pickle=False) as archive:
            parts.append(dict(archive))
    require(all(x.keys() == parts[0].keys() for x in parts), "batch keys changed")
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def metadata(group):
    return dict(
        index=np.array([t.index for t in group]),
        donor=np.array([group[i ^ 1].index for i in range(len(group))]),
        **{
            k: np.asarray([getattr(t, k) for t in group])
            for k in ("codes", "slots", "labels", "permutation", "cues")
        },
    )


@torch.no_grad()
def run(model, head, probes, readers, fixtures, cases, out, log, deadline):
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)

    def preflight():
        ref, reads = references(model, head, probes, readers, fixtures)
        scores = compare(model, readers, fixtures, reads)
        require(
            all(np.isfinite(v).all() for v in (*ref.values(), *scores.values())),
            "training fixture nonfinite",
        )

    _, seconds = log.measure("preflight", preflight)
    cost = budget(seconds, deadline - time.monotonic())
    save(out / "preflight.json", dict(cost, peak=peaks(model.device)))
    require(cost["admitted"], "preflight cost exceeds remaining time")
    cached = []
    for j, group in enumerate(batches(cases)):
        (ref, reads), _ = log.measure(
            "references", references, model, head, probes, readers, group, batch=j
        )
        store(out, f"ref-{j}.npz", dict(**metadata(group), **ref))
        cached.append((group, reads))
    refs = collect(out, "ref")
    health = reference_report(refs)
    save(out / "references.json", health)
    scores = None
    if health["passed"]:
        for j, (group, reads) in enumerate(cached):
            require(
                np.array_equal(refs["signals"][16 * j : 16 * (j + 1)], reads["both"].cpu().numpy()),
                "comparison signal drift",
            )
            row, _ = log.measure("compare", compare, model, readers, group, reads, batch=j)
            store(out, f"comparison-{j}.npz", row)
        scores = collect(out, "comparison")
    require(initial == fingerprint(model, modules, probes), "frozen state drift")
    result = recount(refs, scores)
    require(result["references"] == health, "reference recount drift")
    files = sorted(out.glob("*.npz")) + [
        out / k for k in ("manifest.json", "preflight.json", "references.json")
    ]
    return dict(
        result,
        updates=0,
        teacher_calls=0,
        frozen=True,
        state_sha256=initial[1],
        peak=peaks(model.device),
        files={p.name: sha(p) for p in files},
    )
