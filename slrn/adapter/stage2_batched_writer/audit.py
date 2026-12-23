"""Recount all stored rows and actual gathers, independently of the timed code."""

import numpy as np

from ..bench import require
from ..stage2_single_fact.audit import decode

LIMITS = {"relative_l2": 0.01, "cosine": 0.99995, "scaled_max": 0.02}


def errors(reference, candidate):
    require(reference.shape == candidate.shape, "row count drift")
    r, c = (decode(x).astype(np.float64) for x in (reference, candidate))
    nr, nc = (np.linalg.norm(x, axis=-1) for x in (r, c))
    require((nr > 0).all() and (nc > 0).all(), "zero vector")
    delta = c - r
    absolute = np.abs(delta).max(-1)
    rel = np.linalg.norm(delta, axis=-1) / nr
    cosine = (c * r).sum(-1) / (nr * nc)
    scaled = absolute / np.abs(r).max(-1)
    failure = (
        (rel > LIMITS["relative_l2"])
        | (cosine < LIMITS["cosine"])
        | (scaled > LIMITS["scaled_max"])
    )
    return {
        "absolute": absolute,
        "scaled_max": scaled,
        "relative_l2": rel,
        "cosine": cosine,
        "unequal": (candidate != reference).sum(-1),
        "failed": failure,
    }


def describe(stats):
    unequal = stats["unequal"]
    result = {
        "rows": unequal.size,
        "unequal_components": int(unequal.sum()),
        "unequal_rows": int((unequal > 0).sum()),
        "bitwise": not bool(unequal.any()),
        "failures": int(stats["failed"].sum()),
        "first_failure": np.argwhere(stats["failed"])[0].tolist()
        if stats["failed"].any()
        else None,
    }
    for name in ("absolute", "scaled_max", "relative_l2", "cosine"):
        v = stats[name]
        i = v.argmin() if name == "cosine" else v.argmax()
        result[name] = {
            "min": float(v.min()),
            "max": float(v.max()),
            "p50_p95_p99": np.quantile(v, [0.5, 0.95, 0.99]).tolist(),
            "worst_index": list(map(int, np.unravel_index(i, v.shape))),
        }
    return result


def compare(rows, name, other):
    return {k: errors(rows[name + "/" + k], rows[other + "/" + k]) for k in ("key", "value")}


def lookup(rows, name):
    key, value = (decode(rows[name + "/" + k]) for k in ("key", "value"))
    dots, selected, signal = (rows[name + "/" + k] for k in ("dots", "selected", "signal"))
    q = rows["query"]
    require(
        q.dtype == dots.dtype == np.float32
        and np.isfinite(dots).all()
        and np.allclose(q @ key.swapaxes(1, 2), dots, rtol=0, atol=1e-5)
        and np.array_equal(dots.argmax(-1), selected)
        and np.array_equal(decode(signal), value[np.arange(len(value))[:, None], selected]),
        "lookup binding drift",
    )
    ties = dots == dots.max(-1, keepdims=True)
    margin = np.diff(np.sort(dots, axis=-1)[..., -2:], axis=-1)
    return {
        "queries": selected.size,
        "ties": int((ties.sum(-1) > 1).sum()),
        "misses": int((selected != rows["target"]).sum()),
        "min_margin": float(margin.min()),
    }, ties


def retrieval(rows, name):
    r, rt = lookup(rows, "reference")
    c, ct = lookup(rows, name)
    a = rows["reference/selected"]
    b = rows[name + "/selected"]
    return {
        "reference": r,
        "candidate": c,
        "disagreements": int((a != b).sum()),
        "correctness_changes": int(((a == rows["target"]) != (b == rows["target"])).sum()),
        "tie_set_changes": int((rt != ct).any(-1).sum()),
        "max_dot_drift": float(np.abs(rows["reference/dots"] - rows[name + "/dots"]).max()),
    }


def audit(rows, archive):
    for k in ("query", "target", "index"):
        require(np.array_equal(rows[k], archive[k]), "archive binding drift")
    ref_ok = (
        np.array_equal(rows["reference/key"], archive["keys"])
        and np.array_equal(rows["reference/value"], archive["I/bank"])
        and np.allclose(rows["reference/dots"], archive["dots"], rtol=0, atol=1e-5)
        and np.array_equal(rows["reference/selected"], archive["selected"])
        and np.array_equal(decode(rows["reference/signal"]), archive["I/signal"])
    )
    streams = compare(rows, "reference", "candidate")
    streams["signal"] = errors(rows["reference/signal"], rows["candidate/signal"])
    lookup_report = retrieval(rows, "candidate")
    ref_ok = bool(
        ref_ok
        and not lookup_report["reference"]["misses"]
        and not lookup_report["reference"]["ties"]
    )
    checks = {}

    def add(label, x, y):
        checks[label] = describe(errors(x, y))

    for k in ("key", "value"):
        add("bank/" + k, rows["reference/" + k][0], rows["bank/" + k])
        add("write/" + k, rows["reference/" + k][0, 8:9], rows["write/" + k])
        add("replacement/" + k, rows["fresh/" + k], rows["replace/" + k][8:9])
    if "single/key" in rows:
        for alt in ("single", "reverse"):
            for k in ("key", "value", "signal"):
                for src in ("reference", "candidate"):
                    add(f"{alt}/{src}/{k}", rows[src + "/" + k], rows[alt + "/" + k])
        for k in ("key", "value"):
            ragged = np.concatenate(
                [rows["reference/" + k][i, :n] for i, n in enumerate((1, 3, 7, 16))]
            )
            add("ragged/" + k, ragged, rows["ragged/" + k])
            add("wide/" + k, rows["wide_single/" + k], rows["wide/" + k])
    extra = {name: retrieval(rows, name) for name in ("single", "reverse") if name + "/key" in rows}
    local = {}
    for prefix, index in [
        ("replace", 8),
        *[(f"edit{i}", i) for i in (0, 8, 15) if f"edit{i}/key" in rows],
    ]:
        mask = np.arange(16) != index
        for k in ("key", "value"):
            before = rows["candidate/" + k][0]
            after = rows[prefix + "/" + k]
            original = before[index : index + 1]
            changed = after[index : index + 1]
            if k == "key":
                add(prefix + "/original", original, changed)
            else:
                local[prefix + "/changed"] = not np.array_equal(original, changed)
            local[prefix + "/" + k] = np.array_equal(before[mask], after[mask])
            fresh = "fresh" if prefix == "replace" else prefix + "_fresh"
            local[prefix + "/fresh/" + k] = np.array_equal(rows[fresh + "/" + k], changed)
    bad = any(
        v["disagreements"] or v["tie_set_changes"] or v["correctness_changes"]
        for v in [lookup_report, *extra.values()]
    )
    bad = (
        bad
        or any(s["failed"].any() for s in streams.values())
        or any(x["failures"] for x in checks.values())
        or not all(local.values())
    )
    return streams, {
        "reference_ok": ref_ok,
        "candidate_ok": not bool(bad),
        "retrieval": lookup_report,
        "other_lookups": extra,
        "controls": checks,
        "locality": local,
    }


def combine(items):
    return {
        name: describe({k: np.concatenate([x[name][k] for x in items]) for k in first})
        for name, first in items[0].items()
    }
