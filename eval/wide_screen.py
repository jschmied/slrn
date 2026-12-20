"""One randomized A1 far/32 intervention per history, shared by every wide fit."""

import json
import math
from hashlib import sha256
from itertools import batched
from pathlib import Path

from slrn.sweep_config import NAMESPACE

_COUNT = 1000
_DATA = 192
_SLOT_SEED = 3644
_BOOT_SEED = 3645
_DRAWS = 10_000
_TOLERANCE = 1e-5
_FILE = "paired.jsonl"
_RATES = ("accuracy", "first_half_accuracy", "joint_switch")
_METRICS = (*_RATES, "nll", *(f"slot_{i}_nll" for i in range(1, 9)))


def inventory(names):
    """One joint file keeps all pairs aligned by construction."""
    return {_FILE}


def _names(pairs):
    from slrn.wide_run import PAIRS

    expected = set(PAIRS.values())
    if (
        len(pairs) != 3
        or any(not isinstance(pair, tuple) for pair in pairs.values())
        or set(pairs.values()) != expected
        or any(not isinstance(k, str) or not k for k in pairs)
    ):
        raise ValueError("expected three matched wide pairs")
    return sorted(name for pair in expected for name in pair)


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _id(index, *, seed=None, load=32):
    if load not in (32, 64):
        raise ValueError("unsupported natural write count")
    # Same seed derivation as data.manifests._id, also available in the parent.
    return sha256(
        _json([_DATA if seed is None else seed, "screening", "A1", load, "far", index])
    ).hexdigest()


def _slots():
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(_SLOT_SEED))
    return rng.permutation(np.tile(np.arange(8), _COUNT // 8)).tolist()


def _cases():
    from data.manifests import Case
    from data.synthetic import generate_ak

    for i in range(_COUNT):
        key = _id(i)
        sample = generate_ak(32, seed=int(key, 16), lag_bin="far", full_load=True)
        yield Case(key, sample, source="A1", phase="screening")


def _prepare(case, index, slot, *, seed=None, load=32):
    import torch

    from data import aspect, manifests
    from data.oracles import dictionary_oracle
    from data.synthetic import WRITE

    aspect.validate(case, "A1", load, _DATA if seed is None else seed, index)
    x = case.sample
    q = x.queries[slot]
    target = int(x.targets[q.position])
    replacement = target ^ (1 + index % 255)
    value = x.value.clone()
    value[q.write_position] = replacement
    expected = x.targets.clone()
    expected[q.position] = replacement
    if not torch.equal(dictionary_oracle(dict(x.public(), value=value)), expected):
        raise ValueError("payload edit must change exactly the selected answer")
    writes = (x.kind == WRITE).nonzero().flatten()
    row = {
        "case_id": case.case_id,
        "fingerprint": manifests.fingerprint(case).hex(),
        "writes": torch.stack((writes, x.key[writes], x.value[writes]), dim=1).tolist(),
        "queries": [[r.position, int(x.key[r.position])] for r in x.queries],
        "slot": slot + 1,
        "query": q.position,
        "target_write": q.write_position,
        "target": target,
        "replacement": replacement,
        "scores": {},
    }
    return row, value


def _wrap(arms, check, *, specs=None):
    from slrn.wide_run import SPECS

    from .c2_screen import _SweepArm, _validate_sweep

    result = {}
    for spec in SPECS if specs is None else specs:
        model = arms[spec.name]
        if model.training:
            raise ValueError("expected restored evaluation models")
        _validate_sweep(spec, model)
        result[spec.name] = _SweepArm(spec, model, check)
    return result


def _score(arm, inputs, edited, rows, targets, check, *, shared_leakage=None):
    import torch

    from .cg_alignment_path import _rank
    from .cg_k_signal import _scores
    from .screen import _forward

    ids = torch.arange(len(rows), device=arm.device)
    times = torch.tensor([[t for t, _ in r["queries"]] for r in rows], device=arm.device)
    slots = torch.tensor([r["slot"] - 1 for r in rows])
    chosen = ids, times[ids, slots.to(arm.device)]
    check()
    logits = _forward(arm, inputs, (ids[:, None], times))
    after = _forward(arm, edited, chosen)
    # Earlier queries may be local to this write. Test only its own distant query.
    if shared_leakage is None:
        off = _forward(arm, inputs, chosen, True)
        off_edit = _forward(arm, edited, chosen, True)
        leakage = (off.double() - off_edit.double()).abs().amax(1)
    else:
        # Split diagnostics change only the memory-on path of this same frozen arm.
        leakage = torch.tensor(shared_leakage, dtype=torch.float64)
        if leakage.shape != (len(rows),) or (leakage < 0).any():
            raise ValueError("invalid shared leakage")
    if not (leakage <= _TOLERANCE).all():
        raise ValueError("memory-off payload leakage")
    batch = torch.arange(len(rows))
    old = targets[batch, slots]
    new = torch.tensor([r["replacement"] for r in rows])
    before = logits[batch, slots]
    predictions = logits.argmax(-1).tolist()
    losses = -logits.double().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    values = []
    for scores, ranks in (
        (_scores(before, old), _rank(before, old)),
        (_scores(after, new), _rank(after, new)),
    ):
        values.append([dict(s, rank=r) for s, r in zip(scores, ranks.tolist(), strict=True)])
    for i, row in enumerate(rows):
        row["scores"][arm.variant] = {
            "predictions": predictions[i],
            "nll": losses[i].tolist(),
            "old": values[0][i],
            "new": values[1][i],
            "leakage": leakage[i].item(),
        }
    return logits


def _inputs(batch, slots, device, *, seed=None, load=32):
    import torch

    rows, values = zip(
        *(_prepare(c, i, slots[i], seed=seed, load=load) for i, c in batch), strict=True
    )
    samples = [c.sample for _, c in batch]
    inputs = {
        k: torch.stack([x.public()[k] for x in samples]).to(device) for k in samples[0].public()
    }
    edited = dict(inputs, value=torch.stack(values).to(device))
    targets = torch.tensor([[int(x.targets[q.position]) for q in x.queries] for x in samples])
    return rows, inputs, edited, targets


def _score_batch(batch, slots, wrapped, device, check, *, seed=None, load=32):
    rows, inputs, edited, targets = _inputs(batch, slots, device, seed=seed, load=load)
    for arm in wrapped.values():
        _score(arm, inputs, edited, rows, targets, check)
    return rows


def evaluate(arms, folder, pairs, check):
    """Score only the frozen cell. Each forward starts with an empty cache."""
    import torch

    check()
    folder = Path(folder)
    attempt = folder / "attempt.json"
    if (
        sorted(arms) != _names(pairs)
        or folder.is_symlink()
        or attempt.is_symlink()
        or not attempt.is_file()
        or set(folder.iterdir()) != {attempt}
    ):
        raise ValueError("expected all six arms and a fresh stage")
    wrapped = _wrap(arms, check)
    device = next(iter(wrapped.values())).device
    if sorted(wrapped) != sorted(arms) or any(m.device != device for m in wrapped.values()):
        raise ValueError("unmatched models or devices")
    slots = _slots()
    digest = sha256()
    with torch.inference_mode(), (folder / _FILE).open("xb") as out:
        for batch in batched(enumerate(_cases()), 32):
            check()
            rows = _score_batch(batch, slots, wrapped, device, check)
            for row in rows:
                line = _json(row) + b"\n"
                out.write(line)
                digest.update(line)
    result = _rebuild(folder, pairs, check)
    if result["files_sha256"][_FILE] != digest.hexdigest():
        raise ValueError("wide scores changed on disk")
    return result


def _integer(x, limit):
    return type(x) is int and 0 <= x < limit


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _history(row, index, slot, seen, *, seed=None, load=32):
    """Reconstruct the manifest fingerprint and labels from sparse public events."""
    import numpy as np

    writes, queries = row["writes"], row["queries"]
    if (
        len(writes) != load
        or len(queries) != 8
        or row["case_id"] != _id(index, seed=seed, load=load)
        or set(row)
        != {
            "case_id",
            "fingerprint",
            "writes",
            "queries",
            "slot",
            "query",
            "target_write",
            "target",
            "replacement",
            "scores",
        }
    ):
        raise ValueError("unexpected A1 history")
    events = np.zeros((5, 512), dtype="<i8")
    events[4] = -100
    bindings = {}
    last = -1
    for j, (pos, key, value) in enumerate(writes):
        if (
            not _integer(pos, 512)
            or pos <= last
            or not _integer(key, 4095)
            or key in bindings
            or not _integer(value, 256)
        ):
            raise ValueError("invalid A1 write")
        last = pos
        events[:3, pos] = (1, key, value)
        bindings[key] = (pos, value, load - 1 - j)
    targets, older, metadata = [], [], []
    for pos, key in queries:
        if not _integer(pos, 512) or pos <= last or not _integer(key, 4095) or key not in bindings:
            raise ValueError("invalid A1 query")
        last = pos
        write, target, later = bindings.pop(key)
        if not 128 <= pos - write <= 255:
            raise ValueError("expected far lag")
        events[:2, pos] = (2, key)
        events[4, pos] = target
        targets.append(target)
        older.append(later >= load // 2)
        metadata.append(
            {
                "position": pos,
                "write_position": write,
                "load_at_query": load,
                "intervening_writes": later,
            }
        )
    edit = [row[k] for k in ("slot", "query", "target_write", "target", "replacement")]
    expected = [
        slot + 1,
        queries[slot][0],
        metadata[slot]["write_position"],
        targets[slot],
        targets[slot] ^ (1 + index % 255),
    ]
    if _json(edit) != _json(expected):
        raise ValueError("unmatched randomized payload edit")
    fingerprint = sha256(row["case_id"].encode())
    fingerprint.update(events.tobytes())
    fingerprint.update(json.dumps(("far", (), (), metadata), sort_keys=True).encode())
    if fingerprint.hexdigest() != row["fingerprint"]:
        raise ValueError("unmatched history fingerprint")
    for value in (targets[slot], row["replacement"]):
        events[2, edit[2]] = value
        digest = sha256(events[:4].tobytes()).digest()
        if digest in seen:
            raise ValueError("duplicate public history or edit")
        seen.add(digest)
    return targets, older


def _outcome(score, targets, slot, replacement):
    predictions, losses = score["predictions"], score["nll"]
    if (
        set(score) != {"predictions", "nll", "old", "new", "leakage"}
        or not isinstance(predictions, list)
        or not isinstance(losses, list)
        or len(predictions) != 8
        or len(losses) != 8
        or any(not _integer(p, 256) for p in predictions)
        or any(not _finite(x) or x < 0 for x in losses)
        or not _finite(score["leakage"])
        or not 0 <= score["leakage"] <= _TOLERANCE
    ):
        raise ValueError("invalid unedited scores or memory-off leakage")
    for side, target in (("old", targets[slot]), ("new", replacement)):
        s = score[side]
        rank, margin, pred = s["rank"], s["margin"], s["prediction"]
        if (
            set(s) != {"rank", "margin", "prediction", "correct", "nll"}
            or not _integer(pred, 256)
            or s["correct"] is not (pred == target)
            or not _integer(rank, 257)
            or rank == 0
            or not _finite(margin)
            or (rank == 1) != (margin > 0)
            or (margin > 0 and pred != target)
            or (margin < 0 and pred == target)
            or not _finite(s["nll"])
            or s["nll"] < 0
            or s["nll"] < math.log(rank) - 1e-12
        ):
            raise ValueError("inconsistent strict target rank")
    if score["old"]["prediction"] != predictions[slot] or score["old"]["nll"] != losses[slot]:
        raise ValueError("unmatched selected query")
    hits = [int(x == y) for x, y in zip(predictions, targets, strict=True)]
    joint = int(score["old"]["rank"] == score["new"]["rank"] == 1)
    return hits, joint, losses, score["leakage"]


def _read(path, names, check):
    import numpy as np

    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular paired file")
    digest, ids, seen = sha256(), sha256(), set()
    slots = _slots()
    scores = {a: [] for a in names}
    older = []
    with path.open("rb") as stream:
        for i, slot in enumerate(slots):
            if i % 32 == 0:
                check()
            line = stream.readline()
            digest.update(line)
            row = json.loads(line)
            if _json(row) + b"\n" != line or sorted(row["scores"]) != names:
                raise ValueError("unexpected score encoding or arm inventory")
            targets, mask = _history(row, i, slot, seen)
            ids.update(row["case_id"].encode())
            older.append(mask)
            for name in names:
                scores[name].append(
                    _outcome(row["scores"][name], targets, slot, row["replacement"])
                )
        if stream.read(1) or len(older) != _COUNT or not np.any(older):
            raise ValueError("invalid A1 coverage")
    return scores, np.array(older), digest.hexdigest(), ids.hexdigest()


def _arrays(records, older):
    import numpy as np

    hits, joint, losses, leakage = zip(*records, strict=True)
    hits = np.asarray(hits)
    losses = np.asarray(losses)
    values = (hits, hits * older, np.asarray(joint)[:, None], losses, *np.hsplit(losses, 8))
    counts = (8 * _COUNT, int(older.sum()), _COUNT)
    summary = {"leakage_checks": _COUNT, "max_memory_off_change": max(leakage)}
    for key, value, n in zip(_RATES, values[:3], counts, strict=True):
        total = int(value.sum())
        summary[key] = {"count": n, "correct": total, "rate": total / n}
    summary["nll"] = float(losses.mean())
    summary["slot_nll"] = losses.mean(axis=0).tolist()
    return summary, values


def _effects(values, older, pairs, check):
    """Resample history indices once per draw, including across training pairs."""
    import numpy as np

    labels = sorted(pairs)
    diffs = [
        tuple(x - y for x, y in zip(values[pairs[k][0]], values[pairs[k][1]], strict=True))
        for k in labels
    ]
    columns = np.stack([np.column_stack([d.sum(axis=1) for d in pair]) for pair in diffs], axis=1)
    denominators = np.ones((_COUNT, len(_METRICS)))
    denominators[:, [0, 3]] = 8
    denominators[:, 1] = older.sum(axis=1)
    totals = denominators.sum(axis=0)
    scales = np.ones(len(_METRICS))
    scales[:3] = 100
    effects = columns.sum(axis=0) * scales / totals
    samples = np.empty((_DRAWS, len(labels) + 1, len(_METRICS)))
    rng = np.random.Generator(np.random.PCG64(_BOOT_SEED))
    for start in range(0, _DRAWS, 100):
        check()
        batch = samples[start : start + 100]
        indices = rng.integers(_COUNT, size=(len(batch), _COUNT), dtype=np.int64)
        indices += np.arange(len(batch))[:, None] * _COUNT
        weights = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        counts = weights @ denominators
        if not counts[:, 1].all():
            raise ValueError("empty older half in bootstrap draw")
        sums = np.einsum("bh,hpm->bpm", weights.astype(float), columns)
        batch[:, :-1] = sums * scales / counts[:, None, :]
        batch[:, -1] = batch[:, :-1].mean(axis=1)
    check()
    limits = np.percentile(samples, [2.5, 97.5], axis=0, method="linear")

    def report(i, points, indices):
        row = {}
        for j, key in enumerate(_METRICS):
            n = int(totals[j]) * len(indices)
            ci = limits[:, i, j].tolist()
            if key in _RATES:
                row[key] = {
                    "count": n,
                    "gained": sum(int((diffs[k][j] > 0).sum()) for k in indices),
                    "lost": sum(int((diffs[k][j] < 0).sum()) for k in indices),
                    "difference_pp": float(points[j]),
                    "ci95_pp": ci,
                }
            else:
                row[key] = {"count": n, "difference_nats": float(points[j]), "ci95_nats": ci}
        return row

    contrasts = {
        label: dict(test=pairs[label][0], reference=pairs[label][1], **report(i, effects[i], [i]))
        for i, label in enumerate(labels)
    }
    average = report(-1, effects.mean(axis=0), range(len(labels)))
    return contrasts, average


def _rebuild(folder, pairs, check):
    check()
    names = _names(pairs)
    attempt = folder / "attempt.json"
    allowed = {"attempt.json", "candidate.json", "report.json", _FILE}
    if (
        folder.is_symlink()
        or not attempt.is_file()
        or any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in folder.iterdir())
    ):
        raise ValueError("unexpected screen inventory")
    try:
        scores, older, digest, ids = _read(folder / _FILE, names, check)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed wide screen records") from exc
    models, values = {}, {}
    for a in names:
        models[a], values[a] = _arrays(scores[a], older)
    contrasts, average = _effects(values, older, pairs, check)
    return {
        "valid": True,
        "namespace": NAMESPACE,
        "data_seed": _DATA,
        "attempt_sha256": sha256(attempt.read_bytes()).hexdigest(),
        "files_sha256": {_FILE: digest},
        "ordered_ids_sha256": ids,
        "cell": {"name": "A1", "split": "far", "n": 32, "histories": _COUNT, "queries": 8 * _COUNT},
        "method": {
            "generator": "NumPy PCG64",
            "slot_seed": _SLOT_SEED,
            "slot_counts": [_COUNT // 8] * 8,
            "slot": "Independent shuffle of repeated slots 1 through 8 in query order",
            "edit": "Target WRITE byte XOR (1 + zero-based history index modulo 255)",
            "joint_switch": "Both full-model target ranks strictly 1 at the assigned slot",
            "leakage": "Maximum absolute change of memory-off logits at that slot",
            "leakage_tolerance": _TOLERANCE,
            "first_half_accuracy": "Targets of writes 1 through 16 in original order",
            "nll": "Unedited query NLL in nats, slots 1 through 8 in order",
            "bootstrap_seed": _BOOT_SEED,
            "draws": _DRAWS,
            "sampling": "Whole histories with replacement, shared across all arms and metrics",
            "effects": "Test minus reference, ratios of summed counts within each draw",
            "average": "Equal pair weights in each draw, counts summed across pairs",
            "interval": "Nominal 95% linear percentiles conditional on fixed fits, no multiplicity correction",
        },
        "models": models,
        "contrasts": contrasts,
        "average": average,
    }


def validate(folder, screen, pairs, check):
    """Rebuild from the paired evidence in the parent and compare the entire report."""
    rebuilt = _rebuild(Path(folder), pairs, check)
    if _json(rebuilt) != _json(screen):
        raise ValueError("unmatched wide screen report")
    return rebuilt
