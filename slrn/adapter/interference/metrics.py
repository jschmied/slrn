"""Exploratory paired recount. No route or head can promote a model."""

from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_metrics import paired_limits
from ..selection.data import SIDES
from ..selection.metrics import accuracy, selection
from ..selection.metrics import summarize as baseline
from .states import ROUTES


def gate(clean, strong, lower):
    return clean and strong and lower >= 0.20


def interpret(clean, passes):
    if not clean:
        return "review_controls"
    if all(passes["delta"]):
        return "same_size_delta"
    if all(passes["quadratic"]):
        return "quadratic_control"
    if any(any(v) for v in passes.values()):
        return "mixed"
    return "neither"


def summarize(data):
    anchor = baseline(data)
    y = data["y"]
    result = {}
    clean = all(a["clean"] for a in anchor["arms"].values())
    for route in ROUTES:
        coeff = {**data, **{f"slots/{s}": data[f"{route}/slots/{s}"] for s in SIDES}}
        slots = {s: selection(coeff, s) for s in SIDES}
        arms = {}
        for arm in ARMS:
            key = f"{arm}/{route}"
            p = accuracy(data, key)
            clean = clean and p["clean"]
            errors = {s: float(data[f"{key}/error/{s}"].max()) for s in (*SIDES, "donor", "zero")}
            require(max(errors.values()) <= 1e-5, "invalid expansion receipt")

            def hit(name, arm=arm):
                return (data[f"{arm}/{name}/original/top"] == y).astype(float)

            current = hit(route)
            gaps = paired_limits(
                len(y),
                {"over_fixed": current - hit("fixed"), "value_remaining": hit("value") - current},
                {},
                0.025,
            )
            quarters = []
            for j in range(4):
                mask = data["target"] // 4 == j
                quarters.append(
                    {
                        "count": int(mask.sum()),
                        "hits": int(current[mask].sum()),
                        "fixed_hits": int(hit("fixed")[mask].sum()),
                    }
                )
            arms[arm] = {
                "probe": p,
                "gaps": gaps,
                "by_quarter": quarters,
                "errors": errors,
                "passes": gate(
                    anchor["arms"][arm]["clean"] and p["clean"],
                    p["strong"],
                    gaps["over_fixed"]["lower"],
                ),
            }
        result[route] = {"slots": slots, "arms": arms}
    passes = {k: [v["arms"][a]["passes"] for a in ARMS] for k, v in result.items()}
    return {
        "anchor": anchor,
        "routes": result,
        "clean": clean,
        "passes": passes,
        "interpretation": interpret(clean, passes),
        "decision": "stop_for_review",
    }
