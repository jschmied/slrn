"""Frozen focal-query order diagnostic. The evidence reader needs only NumPy."""

import base64
import json
from hashlib import sha256
from itertools import batched
from pathlib import Path
from random import Random

_COUNT = 1024
_SEED = 194
_BOOT = 3663
_DRAWS = 10_000
_TOL = 1e-5
_FILE = "order.jsonl"
_OFFSETS = {
    "first": (4, 8, 12, 16, 20, 24, 28),
    "nearby": (-28, -24, -20, -16, -12, -8, -4),
    "distant": (-69, -68, -67, -66, -65, -64, -63),
}
_PAIRS = tuple((f"Delta-b10-wide{i}", f"M0-wide{i}") for i in (25, 26, 27))
_NAMES = tuple(name for pair in _PAIRS for name in pair)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _layout(index):
    """An isolated stream keeps rejection sampling local to each base."""
    rng = Random(f"{_SEED}:{index}")
    rank = index % 32
    rejected = 0
    while True:
        t = rng.randint(256, 440)
        times = sorted(rng.sample(range(t - 252, t - 128), 32))
        candidates = [p for p in times if p != times[rank] and 197 <= t - p <= 227]
        if len(candidates) >= 7:
            break
        rejected += 1
    keys = rng.sample(range(4095), 32)
    writes = [[p, k, rng.randrange(256)] for p, k in zip(times, keys, strict=True)]
    companions = sorted(rng.sample(candidates, 7))
    rng.shuffle(companions)
    return {
        "index": index,
        "rejections": rejected,
        "rank": rank + 1,
        "time": t,
        "lag": t - times[rank],
        "target": writes[rank][2],
        "writes": writes,
        "companions": companions,
    }


def _layouts(check):
    layouts = []
    for i in range(_COUNT):
        if i % 32 == 0:
            check()
        layouts.append(_layout(i))
    if len({_json(x["writes"]) for x in layouts}) != _COUNT:
        raise ValueError("duplicate order base")
    return layouts


def _sample(layout, version):
    from data.manifests import check_sample
    from data.synthetic import WRITE, _events

    t = layout["time"]
    writes = {p: (k, v) for p, k, v in layout["writes"]}
    focal, key, target = layout["writes"][layout["rank"] - 1]
    queries = {t + d: w for d, w in zip(_OFFSETS[version], layout["companions"], strict=True)}
    queries[t] = focal
    sample = _events(512, writes, queries, "far")
    check_sample(sample, full_load=True)
    observed = (sample.kind == WRITE).nonzero().flatten().tolist()
    q = sample.queries[0 if version == "first" else -1]
    if (
        observed != list(writes)
        or sample.key[observed].tolist() != [k for k, _ in writes.values()]
        or sample.value[observed].tolist() != [v for _, v in writes.values()]
        or {r.position: r.write_position for r in sample.queries} != queries
        or q.position != t
        or q.lag != layout["lag"]
        or q.intervening_writes != 32 - layout["rank"]
        or int(sample.key[t]) != key
        or int(sample.targets[t]) != target
        or target != layout["target"]
    ):
        raise ValueError("unmatched focal query or public events")
    return sample


def _forward(model, arm, inputs, times):
    """Check each actual focal matrix against its final cache, after all writes."""
    import torch

    traces = []

    def trace_full_batch(module, args, kwargs):
        # Keep the wrapper's separate one-token padding probe trace-free.
        if kwargs["kind"].size(1) == 512:
            kwargs["traces"] = traces

    with model.register_forward_pre_hook(trace_full_batch, with_kwargs=True):
        logits, cache = arm(**inputs, memory_off=False)
    if len(traces) != 2 or not torch.isfinite(logits).all():
        raise ValueError("missing order traces or nonfinite logits")
    idx = (torch.arange(len(times), device=arm.device), times)
    matrices = []
    for trace, block in zip(traces, cache, strict=True):
        state = trace.states[idx]
        if state.dtype != torch.float32 or not torch.equal(state, block.state):
            raise ValueError("focal matrix differs from the final cache")
        matrices.append(state)
    return logits[idx].cpu().numpy(), torch.stack(matrices, dim=1).cpu().numpy()


def _batch(layouts, arms, wrapped, check):
    import numpy as np
    import torch

    device = wrapped[_NAMES[0]].device
    times = torch.tensor([x["time"] for x in layouts], device=device)
    rows = [{"layout": x, "models": {}} for x in layouts]
    for version in _OFFSETS:
        check()
        fields = [_sample(x, version).public() for x in layouts]
        inputs = {k: torch.stack([f[k] for f in fields]).to(device) for k in fields[0]}
        for name in _NAMES:
            check()
            logits, states = _forward(arms[name], wrapped[name], inputs, times)
            for row, vector, blocks in zip(rows, logits, states, strict=True):
                record = row["models"].setdefault(name, {})
                record[version] = {
                    "logits": base64.b64encode(vector.astype("<f4", copy=False).tobytes()).decode(),
                    "matrices": [
                        sha256(np.where(m == 0, 0, m).astype("<f4").tobytes()).hexdigest()
                        for m in blocks
                    ],
                }
    return rows


def _observations(row, layout):
    """Check all three views and derive focal hits and NLL from raw FP32 logits."""
    import numpy as np

    if (
        set(row) != {"layout", "models"}
        or _json(row["layout"]) != _json(layout)
        or set(row["models"]) != set(_NAMES)
    ):
        raise ValueError("unmatched order layout or arms")
    target = layout["target"]
    outcomes = []
    for name in _NAMES:
        views = row["models"][name]
        if set(views) != set(_OFFSETS):
            raise ValueError("incomplete order variants")
        scores = []
        for version in _OFFSETS:
            data = views[version]
            matrices = data["matrices"]
            if (
                set(data) != {"logits", "matrices"}
                or not isinstance(matrices, list)
                or len(matrices) != 2
                or any(
                    not isinstance(d, str) or len(d) != 64 or bytes.fromhex(d).hex() != d
                    for d in matrices
                )
                or matrices != views["first"]["matrices"]
            ):
                raise ValueError(f"order matrix invariance failed for {name} at {layout['index']}")
            raw = base64.b64decode(data["logits"], validate=True)
            logits = np.frombuffer(raw, dtype="<f4")
            if logits.shape != (256,) or not np.isfinite(logits).all():
                raise ValueError("invalid focal logits")
            scores.append(logits)
        scores = np.asarray(scores, dtype=np.float64)
        pred = scores.argmax(axis=1)
        change = float(np.abs(scores[2] - scores[0]).max())
        if change > _TOL or pred[2] != pred[0]:
            raise ValueError(f"distant order control failed for {name} at {layout['index']}")
        shifted = scores - scores.max(axis=1, keepdims=True)
        nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[:, target]
        outcomes.append([*(pred == target), *nll, change])
    return outcomes


def _intervals(columns, check):
    """Each base contributes one focal score, so every draw has the same denominator."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(_BOOT))
    samples = np.empty((_DRAWS, columns.shape[1] + 1, 2))
    for start in range(0, _DRAWS, 100):
        check()
        batch = samples[start : start + 100]
        indices = rng.integers(_COUNT, size=(len(batch), _COUNT), dtype=np.int64)
        indices += np.arange(len(batch))[:, None] * _COUNT
        weights = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        batch[:, :-1] = np.einsum("bh,hpm->bpm", weights.astype(float), columns) / _COUNT
        batch[:, -1] = batch[:, len(_NAMES) : -1].mean(axis=1)
    check()
    return np.percentile(samples, [2.5, 97.5], axis=0, method="linear")


def _summary(layouts, outcomes, digest, check):
    import numpy as np

    data = np.asarray(outcomes, dtype=np.float64)
    hits, loss = data[:, :, :3], data[:, :, 3:6]
    within = np.stack(
        [100 * (hits[:, :, 1] - hits[:, :, 0]), loss[:, :, 1] - loss[:, :, 0]], axis=-1
    )
    paired = within[:, ::2] - within[:, 1::2]
    columns = np.concatenate([within, paired], axis=1)
    means = columns.mean(axis=0)
    means = np.vstack([means, means[len(_NAMES) :].mean(axis=0)])
    ci = _intervals(columns, check)

    def effect(i):
        return {
            "difference_pp": float(means[i, 0]),
            "ci95_pp": ci[:, i, 0].tolist(),
            "difference_nats": float(means[i, 1]),
            "ci95_nats": ci[:, i, 1].tolist(),
        }

    models = {}
    for i, name in enumerate(_NAMES):
        models[name] = {
            "versions": {
                v: {
                    "correct": int(hits[:, i, j].sum()),
                    "accuracy": float(hits[:, i, j].mean()),
                    "nll": float(loss[:, i, j].mean()),
                }
                for j, v in enumerate(_OFFSETS)
            },
            "nearby_minus_first": effect(i),
            "gained": int((within[:, i, 0] > 0).sum()),
            "lost": int((within[:, i, 0] < 0).sum()),
            "max_distant_logit_change": float(data[:, i, 6].max()),
            "same_distant_predictions": _COUNT,
            "invariant_matrices_per_block": [_COUNT, _COUNT],
        }
    return {
        "valid": True,
        "files_sha256": {_FILE: digest},
        "seed": _SEED,
        "histories": _COUNT,
        "rejections": sum(x["rejections"] for x in layouts),
        "layouts_sha256": sha256(_json(layouts)).hexdigest(),
        "method": {
            "layout": "Random seeded by decimal seed and zero-based index joined by a colon, rank 1 + index modulo 32",
            "companion_offsets": {k: list(v) for k, v in _OFFSETS.items()},
            "logits": "Base64 little-endian FP32 in byte order 0 through 255",
            "matrices": "SHA-256 of each focal FP32 matrix in little-endian row order with signed zero normalized",
            "control_tolerance": _TOL,
            "effect": "Nearby minus first, then b10 minus M0 in percentage points and nats",
            "draws": _DRAWS,
            "bootstrap_seed": _BOOT,
            "sampling": "NumPy PCG64 whole bases with replacement, shared by every model and comparison",
            "interval": "Nominal conditional 95% linear percentiles with equal pair weights",
        },
        "models": models,
        "contrasts": {
            f"{test}_vs_{ref}": {"test": test, "reference": ref, **effect(len(_NAMES) + i)}
            for i, (test, ref) in enumerate(_PAIRS)
        },
        "average": effect(-1),
    }


def _rebuild(folder, check):
    check()
    path = Path(folder) / _FILE
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular order evidence")
    layouts = _layouts(check)
    digest = sha256()
    outcomes = []
    with path.open("rb") as stream:
        for i, layout in enumerate(layouts):
            if i % 16 == 0:
                check()
            line = stream.readline(65536)
            digest.update(line)
            try:
                row = json.loads(line)
                if _json(row) + b"\n" != line:
                    raise ValueError("noncanonical order evidence")
                outcomes.append(_observations(row, layout))
            except (KeyError, TypeError, AttributeError, OverflowError) as exc:
                raise ValueError("malformed order evidence") from exc
        if stream.read(1):
            raise ValueError("extra order evidence")
    return _summary(layouts, outcomes, digest.hexdigest(), check)


def validate(folder, report, check):
    """Replay the layouts, controls and paired estimates without loading a model."""
    rebuilt = _rebuild(folder, check)
    if _json(rebuilt) != _json(report):
        raise ValueError("unmatched frozen order report")
    return rebuilt


def evaluate(arms, folder, check):
    import torch

    from .wide_screen import _wrap

    check()
    if set(arms) != set(_NAMES):
        raise ValueError("expected all six frozen wide models")
    wrapped = _wrap(arms, check)
    if len({a.device for a in wrapped.values()}) != 1:
        raise ValueError("unmatched order devices")
    layouts = _layouts(check)
    digest = sha256()
    try:
        output = (Path(folder) / _FILE).open("xb")
    except FileExistsError as exc:
        raise ValueError("order evidence already exists") from exc
    with output as stream, torch.inference_mode():
        for group in batched(layouts, 16):
            try:
                rows = _batch(group, arms, wrapped, check)
            except FloatingPointError as exc:
                raise ValueError("nonfinite order forward") from exc
            for row in rows:
                line = _json(row) + b"\n"
                stream.write(line)
                digest.update(line)
                _observations(row, row["layout"])
    result = _rebuild(folder, check)
    if result["files_sha256"][_FILE] != digest.hexdigest():
        raise ValueError("order evidence changed on disk")
    return result
