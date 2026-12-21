"""Prespecified write contrasts and descriptive edit decompositions."""

import numpy as np

from ..addressing.polarity import ARMS
from ..bench import require
from ..interference.metrics import gate
from ..interference.metrics import summarize as replay
from ..s1_data import SEEDS
from ..s1_metrics import paired_limits
from ..selection.data import SIDES
from ..selection.metrics import accuracy, selection
from .states import ROUTES


def draw_weights(n):
    require(n > 0 and n % 2 == 0, "invalid donor count")
    pairs = n // 2
    draws = np.random.default_rng(SEEDS["bootstrap"]).integers(pairs, size=(10000, pairs))
    return np.stack([np.bincount(d, minlength=pairs) for d in draws])


def contrast(hit, earlier, weights):
    # Recompute BOTH group denominators on each shared draw before differencing.
    def group(mask):
        totals = lambda v: v.reshape(len(hit) // 2, -1).sum(axis=1)
        den = totals(mask)
        num = totals(hit & mask)
        n = weights @ den
        require(np.all(n > 0), "undefined order contrast")
        return {"hits": int(num.sum()), "count": int(den.sum())}, (weights @ num) / n

    left, x = group(earlier)
    right, y = group(~earlier)
    lo, hi = np.quantile(x - y, [0.025, 0.975])
    return {
        "earlier": left,
        "later": right,
        "estimate": left["hits"] / left["count"] - right["hits"] / right["count"],
        "lower": float(lo),
        "upper": float(hi),
    }


def details(data, arm, route, weights):
    path = f"{arm}/{route}"
    target = data["target"]
    edited = data["change"][:, None]
    which = np.take_along_axis(target, edited, axis=1)
    keep = target != which
    same_name = data["name"] == which
    same_relation = data["relation"] == which
    require(
        not (same_name & same_relation).any()
        and np.array_equal(~keep, edited == np.arange(target.shape[1])),
        "invalid edit groups",
    )
    top = data[path + "/original/top"]
    hit = top == data["y"]
    flip = top != data[path + "/edited/top"]
    earlier = data["relation"] < target
    drift = {s: data[f"{path}/drift/{s}"] for s in ("edited", "rest", "inner", "total")}
    rows = data[path + "/drift/rows"]
    require(
        np.allclose(
            np.take_along_axis(rows, which[..., None], axis=-1)[..., 0],
            drift["edited"],
            rtol=1e-10,
            atol=1e-12,
        )
        and np.allclose(
            drift["total"] ** 2,
            drift["edited"] ** 2 + drift["rest"] ** 2 + 2 * drift["inner"],
            rtol=1e-9,
            atol=1e-12,
        ),
        "edit drift mismatch",
    )

    def describe(mask):
        out = {
            "count": int(mask.sum()),
            "flips": int(flip[mask].sum()),
            "hits": int(hit[mask].sum()),
        }
        if mask.any():
            out["means"] = {k: float(v[mask].mean()) for k, v in drift.items()}
        return out

    return {
        "order": contrast(hit, earlier, weights),
        "quarters": [
            {
                key: describe((target // 4 == i) & mask)
                for key, mask in (("earlier", earlier), ("later", ~earlier))
            }
            for i in range(4)
        ],
        "edits": {
            key: describe(mask)
            for key, mask in (
                ("changed", ~keep),
                ("name", same_name),
                ("relation", same_relation),
                ("other", keep & ~same_name & ~same_relation),
                ("before", target < which),
                ("after", target > which),
                ("flipped", keep & flip),
                ("stable", keep & ~flip),
            )
        },
    }


def order_result(details):
    forward = [p["order"] for p in details["delta"].values()]
    reverse = [p["order"] for p in details["reverse"].values()]
    if all(p["lower"] > 0 for p in forward):
        if all(p["upper"] < 0 for p in reverse):
            return "supports_overwrite"
        if all(p["lower"] > 0 for p in reverse):
            return "persistent_order_effect"
    return "inconclusive"


def interpret(clean, passes):
    if not clean:
        return "review_controls"
    if all(passes["ridge"]):
        return "same_size_ridge"
    if all(passes["centered"]):
        return "centered_control"
    if any(passes["ridge"]) or any(passes["centered"]):
        return "mixed"
    return "neither"


def summarize(data):
    prior = replay(data)
    weights = draw_weights(len(data["y"]))
    slices = {
        route: {a: details(data, a, route, weights) for a in ARMS}
        for route in ("fixed", "delta", "quadratic", *ROUTES)
    }
    routes = {}
    clean = prior["clean"]
    for route in ROUTES:
        mapped = {**data, **{f"slots/{s}": data[f"{route}/slots/{s}"] for s in SIDES}}
        slots = {s: selection(mapped, s) for s in SIDES}
        arms = {}
        for arm in ARMS:
            key = f"{arm}/{route}"
            probe = accuracy(data, key)
            clean = clean and probe["clean"]
            errors = {s: float(data[f"{key}/error/{s}"].max()) for s in (*SIDES, "donor", "zero")}
            if route == "ridge":
                errors["permutation"] = max(
                    float(data[f"{key}/permutation/{s}"].max()) for s in SIDES
                )
            require(max(errors.values()) <= 1e-5, "invalid audit error")
            hits = {
                r: (data[f"{arm}/{r}/original/top"] == data["y"]).astype(float)
                for r in ("fixed", "value", "delta", "quadratic", route)
            }
            gaps = paired_limits(
                len(data["y"]),
                {
                    "over_fixed": hits[route] - hits["fixed"],
                    "value_remaining": hits["value"] - hits[route],
                    "over_delta": hits[route] - hits["delta"],
                    "over_quadratic": hits[route] - hits["quadratic"],
                },
                {},
                0.025,
            )
            arms[arm] = {
                "probe": probe,
                "errors": errors,
                "gaps": gaps,
                "passes": gate(
                    prior["clean"] and probe["clean"], probe["strong"], gaps["over_fixed"]["lower"]
                ),
            }
        routes[route] = {"arms": arms, "slots": slots}
    passes = {k: [v["arms"][a]["passes"] for a in ARMS] for k, v in routes.items()}
    return {
        "interference": prior,
        "routes": routes,
        "slices": slices,
        "passes": passes,
        "clean": clean,
        "order_result": order_result(slices) if clean else "review_controls",
        "interpretation": interpret(clean, passes),
        "decision": "stop_for_review",
    }
