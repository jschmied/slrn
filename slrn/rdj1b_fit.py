"""RD-J1B paired trial grid. The check callback accepts a frozen program only."""

import base64
import hashlib
from time import perf_counter

import numpy as np
import torch

from . import rdj1b_net as net
from . import rdj1b_program as program

SECONDS = 10
MATRIX = {(k, w): (("sparse",) if k == "sindy" else ("joint",)) for k, w in net.BASES + net.LEARNED}
for pair in net.LEARNED + net.STATIC:
    MATRIX[pair] = MATRIX.get(pair, ()) + net.HEADS
NAMES = tuple(f"{k}.{w}.{head}" for (k, w), heads in MATRIX.items() for head in heads)
EXCEPTIONS = (TimeoutError, FloatingPointError, program.ByteBudget, np.linalg.LinAlgError)


def seed_for(seed, budget, w, i):
    return int(np.random.SeedSequence([seed, 732, budget, w, i]).generate_state(1)[0])


def prepare(rows, k, w, i, seed, smoke, start):
    m = net.normalized(rows)
    x, a, y = net.tensors(rows, m)
    if k in net.FIXED:
        m.update(program.static_map(k, w, x.reshape(-1, 8).numpy(), seed))
        return m, None, {}
    model = net.initialize(k, w, i, seed)
    steps = 1000 if k in net.ENC else 2000
    history = net.train(model, x, a, y, i, seed + 1, 2 if smoke else steps, start + SECONDS)
    model.eval().requires_grad_(False)
    if k in net.ENC or k == "sindy":
        m.update(
            {key: v for key, v in net.arrays(model).items() if key.startswith(("enc.", "dec."))}
        )
    return m, model, history


def compile_head(rows, shared, spec, seed, smoke, deadline):
    k, w, head, i = spec
    m, model, _ = shared
    if head == "joint":
        return {
            "mu": m["mu"],
            "sd": m["sd"],
            **{"net." + key: v for key, v in net.arrays(model).items()},
        }, {}
    x, a, y = net.tensors(rows, m)
    if model is not None:
        x, y = model.encode(x), model.encode(y)
    elif "lift" in m:
        lift = torch.from_numpy(m["lift"])
        x, y = x @ lift, y @ lift
    if head == "generic":
        torch.manual_seed(seed + 2)
        refit = net.generic(w, i)
        info = net.train(refit, x, a, y, i, seed + 3, 2 if smoke else 1000, deadline)
        return {**m, **{"head." + key: v for key, v in net.arrays(refit).items()}}, info
    x, a, y = [v.flatten(0, 1).numpy() for v in (x, a, y)]
    z = np.column_stack([x, a])
    if head == "affine":
        coeff = program.affine(x, a, y - x, i)
    elif head == "sparse":
        degree, cut = (
            (2, (1e-5, 1e-3)[i // 2]) if k == "sindy" else (2 + i // 2, (1e-4, 1e-2)[i % 2])
        )
        coeff = program.sparse(z, y - x, degree, cut)
    else:
        assert head == "grammar"
        coeff = program.symbolic(z, y - x, i)
    return {**m, **coeff}, {}


def failure(exc, t):
    return {"status": type(exc).__name__, "reason": str(exc), "total_s": t, "dev": None}


def group(rows, k, w, i, heads, seed, smoke, validate):
    start = perf_counter()
    try:
        packet = rows.copy(order="C")
        shared = prepare(packet, k, w, i, seed, smoke, start)
    except EXCEPTIONS as exc:
        return {h: failure(exc, perf_counter() - start) for h in heads}
    spent = perf_counter() - start
    results = {}
    for head in heads:
        begin = perf_counter()
        spec = (k, w, head, i)
        deadline = begin + SECONDS - spent
        try:
            values, extra = compile_head(packet, shared, spec, seed, smoke, deadline)
            blob, api, state = program.replay(spec, values, packet)
            built = spent + perf_counter() - begin
            if built > SECONDS:
                raise TimeoutError("compile")
            dev = validate(api) if validate else None
            elapsed = spent + perf_counter() - begin
            if elapsed > SECONDS:
                raise TimeoutError("check")
            results[head] = {
                "status": "ok",
                "dev": dev if dev is not None and np.isfinite(dev) else None,
                "total_s": elapsed,
                "fit_s": built,
                "shared_s": spent,
                "backbone": shared[2],
                "refit": extra,
                "state_bytes": state,
                "bytes": len(blob),
                "scalars": sum(v.size for v in values.values() if v.dtype == np.float32),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "program": base64.b64encode(blob).decode("ascii"),
                "completed_by_s": [t for t in (1, 5, 10) if elapsed <= t],
            }
        except EXCEPTIONS as exc:
            results[head] = failure(exc, spent + perf_counter() - begin)
    return results


def grid(rows, seed, smoke, validate, requests=None):
    if requests is None:
        requests = {name: list(range(4)) for name in NAMES}
    out = {name: {} for name in requests}
    for (k, w), heads in MATRIX.items():
        prefix = f"{k}.{w}."
        for i in range(4):
            group_heads = [head for head in heads if i in requests.get(prefix + head, ())]
            if not group_heads:
                continue
            result = group(
                rows, k, w, i, group_heads, seed_for(seed, len(rows) * 4, w, i), smoke, validate
            )
            for head, row in result.items():
                out[prefix + head][str(i)] = row
    return out


def rank(rows, name, i):
    logs = [c[name][str(i)] for c in rows.values()]
    return (
        max(r["dev"] if r["dev"] is not None else float("inf") for r in logs),
        sum(r.get("fit_s", float("inf")) for r in logs),
        sum(r.get("bytes", 0) for r in logs),
        name,
        i,
    )


def choose(rows):
    selected = {}
    for name in NAMES:
        best = min(rank(rows, name, i) for i in range(4))
        # Infinite errors remain in the ranking. If every configuration
        # misses, use the time/bytes tie-break among complete legal programs.
        if np.isfinite(best[1]):
            selected[name] = best[-1]
    # In addition to every family's own best, transfer the compiler's index
    # within each representation. Pair E1 and E2 also at E2's locked index.
    requests = {name: [i] for name, i in selected.items()}
    for name in NAMES:
        k, w, _ = name.split(".")
        if k not in net.ENC + net.FIXED:
            continue
        indices = [selected.get(f"{k}.{w}.sparse")]
        if k == "e1" and w == "2":
            indices.append(selected.get(net.PRIMARY))
        for i in indices:
            if i is not None and all(c[name][str(i)]["status"] == "ok" for c in rows.values()):
                requests[name] = sorted(set(requests.get(name, []) + [i]))
    return selected, requests
