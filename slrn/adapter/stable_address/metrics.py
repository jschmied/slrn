"""Descriptive paired limits for the new reads. Crossed variants never enter gates."""

import numpy as np

from ..addressing.polarity import ARMS
from ..bench import require
from ..interference.metrics import gate
from ..s1_metrics import paired_limits
from ..selection.data import SIDES
from ..selection.metrics import accuracy, selection
from ..write_order.metrics import details, draw_weights
from ..write_order.metrics import summarize as replay
from .panel import CROSSED, ROUTES


def groups(data):
    target = data["target"]
    edited = np.take_along_axis(target, data["change"][:, None], axis=1)
    name = data["name"] == edited
    relation = data["relation"] == edited
    other = ~(name | relation)
    return {
        "name": name,
        "relation": relation,
        "before": other & (target < edited),
        "after": other & (target > edited),
    }


def agreements(data, key, label):
    original = data[key + "/original/top"]
    edited = data[key + "/edited/top"]
    path = f"cross/{key}/{label}"
    top = data[path + "/top"]
    left, right = top == original, top == edited
    d = {k: data[f"{path}/drift/{k}"] for k in ("edited", "rest", "inner", "total")}
    row = np.take_along_axis(data["target"], data["change"][:, None], axis=1)
    require(
        np.allclose(
            d["total"] ** 2,
            d["edited"] ** 2 + d["rest"] ** 2 + 2 * d["inner"],
            atol=1e-12,
            rtol=1e-9,
        )
        and np.allclose(
            np.take_along_axis(data[path + "/drift/rows"], row[..., None], axis=2)[..., 0],
            d["edited"],
            atol=1e-12,
            rtol=1e-10,
        ),
        "crossed drift mismatch",
    )
    out = {}
    for name, m in groups(data).items():
        out[name] = {
            "count": int(m.sum()),
            "original_only": int((m & left & ~right).sum()),
            "edited_only": int((m & right & ~left).sum()),
            "both": int((m & left & right).sum()),
            "neither": int((m & ~left & ~right).sum()),
            "endpoint_flips": int((m & (original != edited)).sum()),
            "means": {k: float(v[m].mean()) for k, v in d.items()} if m.any() else {},
        }
    return out


def geometry(data):
    spectrum = data["address/spectrum"]
    require(
        spectrum.shape == (len(data["y"]), 16)
        and np.all(np.diff(spectrum, axis=1) >= 0)
        and spectrum.min() >= -1e-8
        and np.allclose(spectrum.sum(axis=1), 16, rtol=1e-5),
        "invalid address spectrum",
    )
    cos = data["shared_add/slots/original"]

    def at(k):
        return np.take_along_axis(cos, data[k][..., None], axis=-1)[..., 0]

    target = at("target")
    require(
        np.array_equal(target, data["address/cosine"])
        and all(
            np.allclose(target - at(k), data["address/margin_" + k], rtol=0, atol=1e-12)
            for k in ("name", "relation")
        ),
        "address margin drift",
    )
    return {
        "min_eigenvalue": float(spectrum.min()),
        "max_eigenvalue": float(spectrum.max()),
        "min_cosine": float(target.min()),
        "mean_cosine": float(target.mean()),
        "foil_margins": {k: float((target - at(k)).mean()) for k in ("name", "relation")},
    }


def interpret(clean, passes):
    if not clean:
        return "review_controls"
    if all(passes["shared_ridge"]):
        return "shared_ridge"
    return "mixed" if any(any(p) for p in passes.values()) else "neither"


def summarize(data):
    order = replay(data)
    clean = order["clean"]
    n = len(data["y"])
    weights = draw_weights(n)
    routes = {}
    for route in ROUTES:
        mapped = {**data, **{f"slots/{s}": data[f"{route}/slots/{s}"] for s in SIDES}}
        require(
            all(np.array_equal(mapped["slots/original"], mapped[f"slots/{s}"]) for s in SIDES),
            "assignment-dependent address",
        )
        arms = {}
        for arm in ARMS:
            key = f"{arm}/{route}"
            probe = accuracy(data, key)
            clean = clean and probe["clean"]
            errors = {s: float(data[f"{key}/error/{s}"].max()) for s in (*SIDES, "donor")}
            if route == "shared_ridge":
                errors["permutation"] = max(
                    float(data[f"{key}/permutation/{s}"].max()) for s in SIDES
                )
            require(max(errors.values()) <= 1e-5, "invalid audit error")
            hits = {
                r: (data[f"{arm}/{r}/original/top"] == data["y"]).astype(float)
                for r in ("fixed", "ridge", "centered", "value", *ROUTES)
            }
            gaps = {
                f"over_{r}": hits[route] - hits[r]
                for r in ("fixed", "ridge", "centered", "shared_add")
                if r != route
            }
            gaps["value_remaining"] = hits["value"] - hits[route]
            limits = paired_limits(n, gaps, {}, 0.025)
            arms[arm] = {
                "probe": probe,
                "errors": errors,
                "gaps": limits,
                "slices": details(data, arm, route, weights),
                "passes": gate(
                    order["clean"] and probe["clean"],
                    probe["strong"],
                    limits["over_fixed"]["lower"],
                ),
            }
        routes[route] = {"arms": arms, "slots": {s: selection(mapped, s) for s in SIDES}}
    passes = {k: [v["arms"][a]["passes"] for a in ARMS] for k, v in routes.items()}
    crossed = {
        r: {a: {label: agreements(data, f"{a}/{r}", label) for label in ("aV", "bU")} for a in ARMS}
        for r in CROSSED
    }
    return {
        "write_order": order,
        "geometry": geometry(data),
        "routes": routes,
        "crossed": crossed,
        "clean": clean,
        "passes": passes,
        "interpretation": interpret(clean, passes),
        "decision": "stop_for_review",
    }
