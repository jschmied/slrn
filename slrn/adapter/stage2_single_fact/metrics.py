"""One paired family and descriptive outcomes, clustered by background."""

import numpy as np

from ..bench import require
from .audit import address, decode
from .inputs import STEPS

DRAWS = 100_000
TAIL = 0.05 / 6
ARMS = ("L", "KV")
PAIRS = (("A", "B"), ("B", "C"), ("C", "restore"), ("A", "C"), ("A", "restore"))


def estimate(x, y=None):
    """Sufficient statistics per background for a ratio of sums."""
    mask = np.ones_like(x, dtype=bool) if y is None else y
    return np.stack(
        [np.where(mask, x, 0).reshape(len(x), -1).sum(1), mask.reshape(len(x), -1).sum(1)], axis=1
    ).astype(float)


def outcome(a, flags, n):
    b = len(a["index"])
    rows = np.arange(b)
    key = (rows, a["change"])
    targets = a["target"]
    edited = targets[key]
    distance = targets - edited[:, None]
    own = a["A/selected"]
    correct = own == targets
    info = address(a)
    out = {
        "slots": {
            "hits": int(correct.sum()),
            "total": correct.size,
            "rescued": int(info["rescued"].sum()),
            "ties": int((info["top_ties"] > 1).sum()),
            "mean_rank": float(info["rank"].mean()),
            "min_margin": float(info["margin"].min()),
        }
    }
    hits = {}
    rates = {}
    for arm in ARMS:
        top = {t: a[f"{t}/{arm}/top"] for t in STEPS}
        hit = hits[arm] = {t: top[t] == a[t + "/y"] for t in STEPS}
        data = rates[arm] = {}
        paths = {}
        for j, t in enumerate(STEPS):
            data[t + "/hit"] = estimate(hit[t])
            data[t + "/NLL"] = estimate(a[f"{t}/{arm}/ce"].astype(float))
            data[t + "/correct_slot_hit"] = estimate(hit[t], correct)
            data[t + "/target"] = estimate(hit[t][key])
            if not j:
                continue
            p = STEPS[j - 1]
            current = hit[t][key]
            prior = hit[p][key]
            data[t + "/strict"] = estimate(current & prior)
            data[t + "/given_hit"] = estimate(current, prior)
            stale = (~current) & (top[t][key] == a[p + "/y"][key])
            older = np.zeros(b, dtype=bool)
            for s in STEPS[: j - 1]:
                older |= top[t][key] == a[s + "/y"][key]
            older &= ~(current | stale)
            data[t + "/stale"] = estimate(stale)
            data[t + "/older"] = estimate(older)
            data[t + "/remaining_miss"] = estimate(~(current | stale | older))
            paths[t] = {
                "correct": int(current.sum()),
                "stale": int(stale.sum()),
                "older": int(older.sum()),
                "other": int((~(current | stale | older)).sum()),
            }
        data["all"] = estimate(np.logical_and.reduce([hit[t][key] for t in STEPS]))
        data["same_prediction"] = estimate(top["restore"][key] == top["A"][key])
        out[arm] = {"paths": paths}
    for p, t in PAIRS:
        name = p + "-" + t
        prev, current = a[p + "/bank"], a[t + "/bank"]
        moved = (current != prev).any(2)
        old = decode(prev)
        size = np.linalg.norm(old, axis=-1)
        require((size > 0).all(), "empty stored row")
        drift = np.linalg.norm(decode(current) - old, axis=-1) / size
        offset = np.arange(n) - edited[:, None]
        out[name] = {}
        for d in range(1 - n, n):
            where = offset == d
            if d and where.any():
                out[name][str(d)] = {
                    "total": int(where.sum()),
                    "changed": int(moved[where].sum()),
                    "relative_mean": float(drift[where].mean()),
                    "relative_max": float(drift[where].max()),
                }
        common = hits["L"][p] & hits["KV"][p]
        for side, mask in (
            ("earlier", distance < 0),
            ("later", distance > 0),
            ("all", distance != 0),
        ):
            prefix = name + "/" + side + "/"
            for arm in ARMS:
                data = rates[arm]
                prior, after = hits[arm][p], hits[arm][t]
                flip = a[f"{p}/{arm}/top"] != a[f"{t}/{arm}/top"]
                for k, v in {
                    "flips": flip,
                    "losses": prior & ~after,
                    "gains": ~prior & after,
                    "changed_miss": flip & ~prior & ~after,
                }.items():
                    data[prefix + k] = estimate(v, mask)
                data[prefix + "prior_loss"] = estimate(~after, mask & prior)
                data[prefix + "common_loss"] = estimate(~after, mask & common)
                data[prefix + "any_loss"] = estimate((mask & prior & ~after).any(1))
                changed = moved[rows[:, None], targets]
                data[prefix + "flip_drift"] = estimate(flip, mask & changed)
                data[prefix + "flip_stable"] = estimate(flip, mask & ~changed)
                if side == "earlier":
                    for i, k in np.argwhere(mask & flip):
                        slot = own[i, k]
                        flags.append(
                            {
                                "load": n,
                                "arm": arm,
                                "pair": name,
                                "earlier_flip": int(a["index"][i]),
                                "question": int(k),
                                "slot": int(slot),
                                "target": int(targets[i, k]),
                                "selected_moved": bool(moved[i, slot]),
                            }
                        )
            if side == "later" and (
                rates["L"][prefix + "common_loss"][:, 0].sum()
                > rates["KV"][prefix + "common_loss"][:, 0].sum()
            ):
                flags.append({"load": n, "pair": name, "excess_later_common_loss": True})
    for arm, h in hits.items():
        for side, mask in (
            ("earlier", distance < 0),
            ("later", distance > 0),
            ("all", distance != 0),
        ):
            lost = ~h["B"] | ~h["C"]
            eligible = mask & h["A"]
            rates[arm][side + "/ever_lost"] = estimate(lost, eligible)
            rates[arm][side + "/any_ever_lost"] = estimate((lost & eligible).any(1))
    return rates, out


def ratio(a):
    x, y = a[..., 0], a[..., 1]
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def weights(b, draws):
    rng = np.random.default_rng(103)
    result = np.empty((draws, b), dtype=float)
    for start in range(0, draws, 2000):
        batch = result[start : start + 2000]
        idx = rng.integers(0, b, batch.shape, dtype=np.int32)
        idx += np.arange(len(batch), dtype=np.int32)[:, None] * b
        batch[:] = np.bincount(idx.ravel(), minlength=batch.size).reshape(batch.shape)
    return result


def compare(rates, draws=DRAWS):
    """Chunk columns to keep common draws affordable even for rare conditional rates."""
    b = len(rates[16]["L"]["all"])
    w = weights(b, draws)
    report = {}
    bounds = {}
    for n, arms in rates.items():
        labels = list(arms["L"])
        results = report[str(n)] = {}
        for start in range(0, len(labels), 12):
            names = labels[start : start + 12]
            data = np.stack([rates[m][arm][k] for m in (n, 16) for arm in ARMS for k in names], 1)
            raw = data.reshape(b, 2, 2, len(names), 2)
            totals = raw.sum(0)
            point = ratio(totals)
            samples = ratio((w @ data.reshape(b, -1)).reshape(draws, 2, 2, len(names), 2))

            def detail(value, s):
                missing = int(np.isnan(s).sum())
                return {
                    "value": None if np.isnan(value) else float(value),
                    "undefined": missing,
                    "ci95": None if missing else np.quantile(s, [0.025, 0.975]).tolist(),
                }

            for j, k in enumerate(names):
                entry = results[k] = {}
                for i, arm in enumerate(ARMS):
                    entry[arm] = dict(
                        detail(point[0, i, j], samples[:, 0, i, j]),
                        numerator=float(totals[0, i, j, 0]),
                        denominator=int(totals[0, i, j, 1]),
                    )
                    if n != 16:
                        entry[arm + "_vs16"] = detail(
                            point[0, i, j] - point[1, i, j],
                            samples[:, 0, i, j] - samples[:, 1, i, j],
                        )
                effect = point[0, 0, j] - point[0, 1, j]
                delta = samples[:, 0, 0, j] - samples[:, 0, 1, j]
                entry["L-KV"] = detail(effect, delta)
                if k in (
                    "B/strict",
                    "C/strict",
                    "restore/strict",
                    "all",
                    "A/target",
                    "B/target",
                    "C/target",
                    "restore/target",
                ):
                    diff = raw[:, 0, 0, j, 0] - raw[:, 0, 1, j, 0]
                    entry.update(wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
                if k in ("B/strict", "all"):
                    lower = float(np.quantile(delta, TAIL, method="linear"))
                    bounds[f"{n}/{k}"] = {
                        "effect": float(effect),
                        "lower": lower,
                        "passed": lower > 0,
                        "disposition": "positive"
                        if lower > 0
                        else "imprecise"
                        if effect > 0
                        else "nonpositive",
                    }
    require(len(bounds) == 6, "bound count")
    passed = {str(n): all(bounds[f"{n}/{k}"]["passed"] for k in ("B/strict", "all")) for n in rates}
    through = [n for n in sorted(rates) if all(passed[str(m)] for m in rates if m <= n)]
    return {"estimates": report, "bounds": bounds, "passed": passed, "through": through}


def recount(records):
    rates, details, flags = {}, {}, []
    for n, a in records.items():
        require(np.array_equal(a["index"], records[16]["index"]), "unpaired loads")
        rates[n], details[str(n)] = outcome(a, flags, n)
        for t in STEPS:
            l, kv = [a[f"{t}/{arm}/top"] == a[t + "/y"] for arm in ARMS]
            details[str(n)][t + "_discordance"] = {
                "wins": int((l & ~kv).sum()),
                "losses": int((kv & ~l).sum()),
            }
    return dict(compare(rates), details=details, flags=flags)
