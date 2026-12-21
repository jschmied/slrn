"""Summaries from the indexed batch archives, with whole donor-pair intervals."""

import numpy as np

from ..bench import require
from ..s1_metrics import paired_limits
from .inputs import ROUTES, SIDES, SPACES


def combine(chunks):
    def join(key):
        xs = [c[key] for c in chunks]
        if "/stem_" in key or key.endswith(("/coefficient", "/small_stock")):
            width = max(x.shape[-1] for x in xs)
            xs = [np.pad(x, ((0, 0), (0, 0), (0, width - x.shape[-1]))) for x in xs]
        return np.concatenate(xs)

    require(all(c.keys() == chunks[0].keys() for c in chunks), "incomplete batches")
    data = {k: join(k) for k in chunks[0]}
    require(len(np.unique(data["index"])) == len(data["index"]), "duplicate histories")
    return data


def pick(x, idx):
    return np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]


def margins(a, meta):
    def gap(x):
        t, n, r = [pick(x, meta[f]) for f in ("target", "name", "relation")]
        return {
            "stronger": t - np.maximum(n, r),
            "name": t - n,
            "relation": t - r,
            "others": (16 * t - x.sum(-1)) / 15,
        }

    # Subtract the first query before averaging for an exact constant-query zero.
    diff = a.astype(float) - a[:, :1]
    center = diff - diff.mean(1, keepdims=True)
    raw = gap(a)
    centred = gap(center)
    null = np.mean([gap(np.roll(center, i, axis=1))["stronger"] for i in range(1, 8)], axis=0)
    top = a == a.max(-1, keepdims=True)
    t = meta["target"]
    metrics = {"raw_" + k: v for k, v in raw.items()} | {
        "center_" + k: v for k, v in centred.items()
    }
    metrics["cyclic_null"] = null
    metrics["top_share"] = pick(top, t) / top.sum(-1)
    for k, x in (("abs", abs(a)), ("energy", a.astype(float) ** 2)):
        den = x.sum(-1)
        metrics[k + "_share"] = np.divide(pick(x, t), den, out=np.zeros_like(den), where=den > 0)
    return metrics


def subset(metrics, mask):
    return {
        "count": int(mask.sum()),
        "means": {k: float(v[mask].mean()) for k, v in metrics.items()} if mask.any() else {},
    }


def selection(data, arm, side):
    terms = {}
    report = {}
    t = data["target"]
    labels = data["labels"]
    if side == "wrong":
        labels = np.take_along_axis(labels, data["permutation"], axis=1)
    targets = np.take_along_axis(labels, t, axis=1)
    require(np.array_equal(targets, data["z" if side == "wrong" else "y"]), "slot/label mismatch")
    groups = {f"quarter_{i + 1}": t // 4 == i for i in range(4)}
    for field in ("name", "relation"):
        foil = data[field]
        groups[field + "_before"] = foil < t
        groups[field + "_after"] = foil > t
        groups[field + "_collision"] = np.take_along_axis(labels, foil, axis=1) == targets
    for route in ("stock", "pre"):
        prefix = f"{arm}/{side}/{route}/"

        def field(name, p=prefix):
            return data[p + name]

        a = field("a")
        metrics = margins(a, data)
        metrics.update(read_deviation=field("read_deviation"), read_norm=field("read_norm"))
        terms[route] = metrics["center_stronger"]
        terms[route + "_above_null"] = terms[route] - metrics["cyclic_null"]
        entry = subset(metrics, np.ones_like(t, dtype=bool))
        entry["groups"] = {k: subset(metrics, v) for k, v in groups.items()}
        entry["zero_coefficients"] = int((abs(a).sum(-1) == 0).sum())
        entry["stem_from_end"] = []
        for offset in range(int(data["lengths"].max())):
            mask = data["lengths"] > offset
            entry["stem_from_end"].append(
                subset(
                    {s: field("stem_" + s)[:, :, offset] for s in ("target", "name", "relation")},
                    mask,
                )
            )
        entry["suffix"] = {
            s: float(field("suffix_" + s).sum() / data["tokens"].sum())
            for s in ("target", "name", "relation")
        }
        for k in ("state", "read"):
            entry[k + "_error_max"] = float(field(k + "_error").max())
            entry[k + "_small"] = int(field(k + "_small").sum())
        report[route] = entry
    terms["pre_minus_stock"] = terms["pre"] - terms["stock"]
    report["intervals"] = paired_limits(len(t), terms, {}, 0.025)
    prefix = f"{arm}/{side}/"
    rms = {r: data[prefix + r + "/rms"] for r in ROUTES}
    report["mean_injection_rms_ratio"] = {r: float(v.mean()) for r, v in rms.items()}
    report["small_stock"] = int((rms["stock"] < 1e-8).sum())
    report["pre_over_stock"] = float(rms["pre"].mean() / max(float(rms["stock"].mean()), 1e-8))
    report["small_oracle"] = int(data[prefix + "oracle/small"].sum())
    report["oracle_rms_max_difference"] = float(abs(rms["stock"] - rms["oracle"]).max())
    report["replay_error_max"] = float(data[prefix + "stock/replay_error"].max())
    return report


def functional(data, arm, space, values, routes=ROUTES, contrasts=()):
    ids = np.asarray(values) if space == "full" else np.arange(len(values))
    valid = data["y"] != data["z"]
    terms, scores = {}, {}
    for route in routes:
        losses = {}
        scores[route] = {}
        for side, matched in zip(SIDES, ("y", "z"), strict=True):
            prefix = f"{arm}/{side}/{route}/{space}_"
            for label in ("y", "z"):
                losses[side, label] = data[prefix + label].astype(float)
            scores[route][side] = {
                "hits": int((data[prefix + "top"] == ids[data[matched]]).sum()),
                "nll": float(losses[side, matched].mean()),
                "count": int(valid.size),
            }
        forward = losses["wrong", "y"] - losses["original", "y"]
        reverse = losses["original", "z"] - losses["wrong", "z"]
        terms[route + "_forward"] = forward
        terms[route + "_reverse"] = reverse
        terms[route + "_B"] = (forward + reverse) * 0.5
        terms[route + "_matched"] = (losses["original", "y"] + losses["wrong", "z"]) * 0.5
        if route != "stock":
            terms[route + "_B_gain"] = terms[route + "_B"] - terms["stock_B"]
            terms[route + "_matched_gain"] = terms["stock_matched"] - terms[route + "_matched"]
    for test, ref in contrasts:
        prefix = f"{test}_vs_{ref}"
        terms[prefix + "_B_gain"] = terms[test + "_B"] - terms[ref + "_B"]
        terms[prefix + "_matched_gain"] = terms[ref + "_matched"] - terms[test + "_matched"]
    masks = {k: valid for k in terms if "_matched" not in k}
    limits = paired_limits(
        len(valid), {k: v * masks.get(k, 1) for k, v in terms.items()}, masks, 0.025
    )
    return {"scores": scores, "intervals": limits}


def summarize(data, arm, values):
    by_side = {s: selection(data, arm, s) for s in SIDES}
    spaces = {s: functional(data, arm, s, values) for s in SPACES}
    m = spaces["restricted"]["intervals"]
    checks = {
        "selection_both": all(
            v["intervals"]["pre_minus_stock"]["lower"] > 0 for v in by_side.values()
        ),
        "binding": m["pre_B"]["lower"] > 0,
        "binding_gain": m["pre_B_gain"]["lower"] > 0,
        "directions": min(m["pre_forward"]["estimate"], m["pre_reverse"]["estimate"]) > 0,
        "matched_nll": m["pre_matched_gain"]["estimate"] > 0,
    }
    return {
        "selection": by_side,
        **spaces,
        "pre_checks": checks,
        "pre_signal": all(checks.values()),
    }
