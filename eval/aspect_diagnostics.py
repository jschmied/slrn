"""Public key participation and paired reversal of memory updates alone."""

import json
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import batched
from unittest.mock import patch

import torch
from torch.nn import functional as F

from data import manifests
from data.synthetic import QUERY, TIME
from slrn import aspect_run
from slrn.delta_model import DeltaMemory
from slrn.matrix_state import rmsnorm_fixed

from . import c2_screen, screen

_LOADS = (16, 32)
_COUNT = 128
_REVERSE = ("Delta", "Delta-lowbeta", "M0")
_TOL = 1e-4


def _participation(keys):
    """Uncentered second moment of equally weighted unit directions."""
    x = keys.flatten(1).double()
    norms = x.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms < 1e-6).any():
        raise ValueError("invalid projected key norm")
    unit = x / norms
    moment = unit.T @ unit / len(unit)
    return 1 / moment.square().sum().item()


def _rank(name, model, check):
    proxy = name in ("C2-0", "D0")
    blocks = []
    # TIME is the reserved temporal sentinel. A-K samples from range(TIME).
    x = model.key(torch.arange(TIME, device=model.key.weight.device))
    for i, block in enumerate(model.blocks, 1):
        check()
        memory = block.memory
        if proxy:
            # CGMemory applies its native channel normalization before flattening.
            keys = memory._key_factor(rmsnorm_fixed(x))
        else:
            keys = memory.W_key(rmsnorm_fixed(x))
        blocks.append(
            {"block": i, "width": keys.shape[1], "participation_rank": _participation(keys)}
        )
    return {
        "kind": "flattened_spectral_key_factor_proxy" if proxy else "matrix_key",
        "keys": len(x),
        "blocks": blocks,
    }


def _subset(audit, check):
    """Reconstruct only the two prefixes, checking the full ID order without other samples."""
    c2_screen._check_audit(audit, check)
    if audit["data_seed"] != 92:
        raise ValueError("functional audit mismatch")
    ids, selected, fingerprints = sha256(), sha256(), sha256()
    groups = {n: [] for n in _LOADS}
    for n in manifests.AK_CELLS["A1"][0]:
        check()
        for i in range(1000):
            key = manifests._id(92, "screening", "A1", n, "far", i)
            ids.update(key.encode())
            if n not in groups or i >= _COUNT:
                continue
            check()
            sample = manifests.generate_ak(n, seed=int(key, 16), lag_bin="far", full_load=True)
            manifests.check_sample(sample, full_load=True)
            if sample.n_writes != n or sample.split != "far" or sample.lag.any():
                raise ValueError("wrong A1 reversal history")
            case = manifests.Case(key, sample, source="A1", phase="screening")
            selected.update(key.encode())
            fingerprints.update(manifests.fingerprint(case))
            groups[n].append(sample)
    if ids.hexdigest() != audit["ordered_ids_sha256"]["A1"] or any(
        len(g) != _COUNT for g in groups.values()
    ):
        raise ValueError("A1 identity or count mismatch")
    return groups, {
        "name": "A1",
        "split": "far",
        "histories_per_load": _COUNT,
        "loads": list(_LOADS),
        "ordered_ids_sha256": selected.hexdigest(),
        "sha256": fingerprints.hexdigest(),
    }


@contextmanager
def _reverse(model, batch, n):
    """Native sparse projections are packed by history, then by increasing write time."""

    def flip(x):
        return x.unflatten(0, (batch, n)).flip(1).flatten(0, 1)

    calls = []

    def wrap(memory, method):
        original = getattr(memory, method)

        def reverse(*args):
            calls.append(memory)
            result = original(*args)
            # Reverse Delta factors before computing any state-dependent correction.
            return tuple(map(flip, result)) if method == "_project" else flip(result)

        return patch.object(memory, method, reverse)

    memories = [b.memory for b in model.blocks]
    with ExitStack() as stack:
        for m in memories:
            method = "_project" if isinstance(m, DeltaMemory) else "write"
            stack.enter_context(wrap(m, method))
        yield
    if calls != memories:
        raise ValueError("expected one reversal per block")


def _batch(model, samples, n, check):
    device = model.key.weight.device
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in fields]).to(device) for k in fields[0]}
    index = inputs["kind"] == QUERY
    check()
    intact = screen._forward(model, inputs, index)
    check()
    with _reverse(model, len(samples), n):
        reversed_logits = screen._forward(model, inputs, index)
    return intact, reversed_logits


def _summary(samples, n, intact, reversed_logits):
    targets = torch.cat([s.targets[s.kind == QUERY] for s in samples])
    # Half always refers to the requested WRITE in the original history.
    first = torch.tensor(
        [q.intervening_writes >= n // 2 for s in samples for q in s.queries], device="cpu"
    )
    scores = torch.stack((intact, reversed_logits)).double()
    predictions = scores.argmax(-1)
    hits = predictions == targets
    nll = F.cross_entropy(scores.flatten(0, 1), targets.repeat(2), reduction="none").view_as(hits)
    delta = (scores[1] - scores[0]).abs().amax(-1)
    rows = []
    for half, mask in (("first", first), ("second", ~first)):
        count = int(mask.sum())
        old, new = hits[:, mask]
        row = {
            "n": n,
            "half": half,
            "queries": count,
            "gained": int((new & ~old).sum()),
            "lost": int((old & ~new).sum()),
            "prediction_changes": int((predictions[0, mask] != predictions[1, mask]).sum()),
            "max_abs_logit_change": float(delta[mask].max()) if count else None,
        }
        for i, label in enumerate(("intact", "reversed")):
            correct = int(hits[i, mask].sum())
            row[label] = {
                "correct": correct,
                "accuracy": correct / count if count else None,
                "nll": float(nll[i, mask].mean()) if count else None,
            }
        row["difference_pp"] = 100 * (row["gained"] - row["lost"]) / count if count else None
        row["nll_change"] = row["reversed"]["nll"] - row["intact"]["nll"] if count else None
        rows.append(row)
    return rows


def _reversal(models, groups, receipt, check):
    arms = {}
    failures = []
    for name in _REVERSE:
        rows = []
        for n, samples in groups.items():
            batches = [_batch(models[name], group, n, check) for group in batched(samples, 32)]
            before, after = (torch.cat(parts) for parts in zip(*batches, strict=True))
            halves = _summary(samples, n, before, after)
            rows.extend(halves)
            if name == "M0":
                if not torch.allclose(after, before, atol=_TOL, rtol=_TOL):
                    failures.append(f"far/{n} logits outside tolerance")
                if any(r["prediction_changes"] for r in halves):
                    failures.append(f"far/{n} changed predictions")
        arms[name] = rows
    return {
        **receipt,
        "arms": arms,
        "m0_control": {"passed": not failures, "failures": failures, "atol": _TOL, "rtol": _TOL},
    }


@torch.inference_mode()
def evaluate(models, folder, audit, check):
    """Replay intact and reversed queries together. No dependency on prior score files."""
    check()
    if set(models) != set(aspect_run.ARMS):
        raise ValueError("expected all six aspect arms")
    ranks = {}
    with ExitStack() as stack:
        for name in aspect_run.ARMS:
            model = models[name]
            namespace = aspect_run.NAMESPACE if name in aspect_run.FITS else c2_screen.NAMESPACE
            c2_screen._validate_model(name, model, namespace)
            stack.callback(model.train, model.training)
            model.eval()
        groups, receipt = _subset(audit, check)
        for name in aspect_run.ARMS:
            with torch.autocast(models[name].key.weight.device.type, enabled=False):
                ranks[name] = _rank(name, models[name], check)
        result = {"rank": ranks, "reversal": _reversal(models, groups, receipt, check)}
    check()
    json.dumps(result, allow_nan=False)
    return result
