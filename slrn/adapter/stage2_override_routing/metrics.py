"""Color calibration and explicit addressed lookups. No backbone in this module."""

import numpy as np

from ..bench import require

TAPS = ("slot", "18", "22", "28")


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(length).all() and (length > 0).all(), "degenerate address vector")
    return x / length


def calibrate(vectors, labels):
    x = vectors.astype(np.float64)
    labels = np.array(labels)
    require(
        x.shape[:2] == (32, 4) and np.array_equal(np.bincount(labels), [8] * 4), "prototype split"
    )
    mean = x.mean(0)
    z = unit(x - mean)
    centers = unit(np.stack([z[labels == i].mean(0) for i in range(4)], 1))
    return {"mean": mean, "centers": centers}


def decode(x, mean, centers):
    z = unit(x.astype(np.float64) - mean)
    sim = np.einsum("ndh,dch->ndc", z, centers)
    return sim, sim.argmax(-1)


def schedule(p):
    """Arrays indexed by family, rule, version, unused edit, then physical row."""
    families = p["families"]
    gold = np.array([[s["address"] for s in f["sources"]] for f in families]).reshape(64, 4, 2)
    require(
        np.all(np.sort(gold, axis=1) == np.arange(4)[None, :, None])
        and (gold[:, :, 0] != gold[:, :, 1]).all(),
        "incomplete remap",
    )
    order = np.array([f["order"] for f in families])
    values = np.empty((64, 4, 2, 2, 4), int)
    for i, f in enumerate(families):
        for r, (a, b) in enumerate(gold[i]):
            c, d = sorted(set(range(4)) - {a, b})
            for v, e in np.ndindex(2, 2):
                bank = f["bank"].copy()
                if v:
                    bank[a], bank[b] = bank[b], bank[a]
                if e:
                    bank[c], bank[d] = bank[d], bank[c]
                values[i, r, v, e] = [bank[k] for k in order[i]]
    return {"gold": gold, "order": order, "values": values}


def audit_schedule(p, gold, order, values):
    """Independent inverse check from prompt classes and logical transpositions."""
    for i, f in enumerate(p["families"]):
        require(
            sorted(order[i]) == sorted(f["bank"]) == list(range(4))
            and order[i].tolist() == f["order"],
            "bad keys",
        )
        for r in range(4):
            pair = f["sources"][2 * r : 2 * r + 2]
            expected = [s["rule"][s["cls"]] for s in pair]
            require(expected == gold[i, r].tolist(), "bad address")
            for v, e in np.ndindex(2, 2):
                for j, k in enumerate(order[i]):
                    src = k
                    if k in expected and v:
                        src = sum(expected) - k
                    if k not in expected and e:
                        src = 6 - sum(expected) - k
                    require(values[i, r, v, e, j] == f["bank"][src], "bad lookup table")


def lookup(address, order, values):
    match = order[:, None, None, :] == address[..., None]
    require((match.sum(-1) == 1).all(), "ambiguous key")
    pos = match.argmax(-1)
    result = np.take_along_axis(values, pos[:, :, None, None, :], axis=-1)
    logical = np.take_along_axis(values, order.argsort(1)[:, None, None, None, :], axis=-1)
    require(
        np.array_equal(result, np.take_along_axis(logical, address[:, :, None, None, :], axis=-1)),
        "physical lookup",
    )
    return pos, result


def evaluate(pred, answers, targets, *, gold, order, values):
    # Payload axis is in B class order. Final pass has never seen this source or rule.
    pos, ids = lookup(pred, order, values)
    _, expected = lookup(gold, order, values)
    _, reversed_ids = lookup(pred, order[:, ::-1], values[..., ::-1])
    require(np.array_equal(ids, reversed_ids), "storage order leak")
    correct = pred == gold
    require(
        np.array_equal(ids == expected, np.broadcast_to(correct[:, :, None, None, :], ids.shape)),
        "wrong payload",
    )
    ix = np.arange(64)[:, None, None, None, None]
    top = answers[ix, ids]
    hit = top == targets[ix, expected]
    changed = (top[:, :, :, 0] != top[:, :, :, 1]).any(-1)
    require(not (changed & correct[:, :, None, :]).any(), "unused edit leakage")
    strict = correct.all(-1) & hit.all((2, 3, 4, 5))
    return {
        "pred": pred,
        "pos": pos,
        "selected": ids,
        "expected": expected,
        "top": top,
        "hit": hit,
        "correct": correct,
        "strict": strict,
        "changed": changed,
    }


def summarize(d):
    return {
        "address": float(d["correct"].mean()),
        "strict": float(d["strict"].mean()),
        "all_rules": float(d["strict"].all(1).mean()),
        "tasks": d["hit"].mean((0, 1, 2, 3, 4)).tolist(),
        "by_rule": d["correct"].mean((0, 2)).tolist(),
        "unused_changes": int(d["changed"].sum()),
    }


def routes(q, table):
    raw = q["address"].reshape(64, 4, 2, 4)
    gold = table["gold"]
    pred = raw[..., 3]
    return {
        **{k: raw[..., i] for i, k in enumerate(TAPS)},
        "wrong": (pred + 1) % 4,
        "clamp": np.repeat(pred[:, :, :1], 2, axis=-1),
        "swap": gold[:, :, ::-1],
    }


def bounds(arms, draws=200000):
    # One shared resampling matrix. Charge each family exactly once per draw.
    idx = np.random.Generator(np.random.PCG64(221)).integers(0, 64, (draws, 64), dtype=np.int64)

    def interval(x, twosided=False):
        vals = x[idx].mean(1)
        return np.quantile(vals, [0.025, 0.975] if twosided else 0.05 / 3).tolist()

    main = arms["direct28"]
    acc = main["correct"].mean((1, 2))
    strict = {k: v["strict"].mean(1) for k, v in arms.items()}
    s = strict["direct28"]
    lo = {
        "address": interval(acc),
        "strict": interval(s),
        "gain": interval(s - strict["directslot"]),
    }
    checks = {
        "address": lo["address"] >= 0.70,
        "strict": lo["strict"] >= 0.40,
        "gain": lo["gain"] > 0.20,
    }
    ci = {k: interval(s - strict[k], True) for k in ("text28", "oracle")}
    return {
        "interpretation": "PASS" if all(checks.values()) else "MISS",
        "lower": lo,
        "failed": [k for k, v in checks.items() if not v],
        "strict_difference_ci95": ci,
    }


def diagnostic_ci(arms, draws=200000):
    idx = np.random.Generator(np.random.PCG64(221)).integers(0, 64, (draws, 64), dtype=np.int64)
    result = {}
    for name in ("matched", "kv_matched", "kv_short", "kv_replay"):
        a = arms[name]
        ref = arms["kv_short" if name == "kv_matched" else "direct"]

        def stats(d):
            return np.column_stack((d["hit"].mean((1, 2, 3, 4)), d["strict"].mean(1)))

        diff = stats(a) - stats(ref)
        result[name] = {
            "reference": "kv_short" if name == "kv_matched" else "direct",
            "delta": diff.mean(0).tolist(),
            "ci95": [np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist() for x in diff.T],
        }
    return result
