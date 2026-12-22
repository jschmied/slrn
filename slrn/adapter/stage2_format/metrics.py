"""Paired format diagnostics and the prespecified single-winner rule."""

import numpy as np

from ..bench import require
from ..stage2_composition.metrics import EDGES
from .inputs import COUNT, EXTENDED, FORMS, LABELS, NO, YES

ORDERS = ("write_AB_cue_AB", "write_BA_cue_AB", "write_AB_cue_BA", "write_BA_cue_BA")
FIELDS = ("index", "top", "forced", "gold", "equal", "unequal", "margin", "nll")


def verify(d, form, start):
    a, b = LABELS[form[0]]
    require(
        set(d) == set(FIELDS)
        and np.array_equal(d["index"], np.arange(start, start + COUNT))
        and all(d[k].shape == (COUNT, 4) and np.isfinite(d[k]).all() for k in FIELDS[1:]),
        "incomplete panel or nonfinite scores",
    )
    m = d["margin"]
    top = d["top"]
    forced = np.where(m == 0, min(a, b), np.where(m > 0, a, b))
    require(
        (d["gold"] == [a, b, b, a]).all()
        and (m == d["equal"] - d["unequal"]).all()
        and (d["nll"] >= 0).all()
        and (d["forced"] == forced).all()
        and (~np.isin(top, [a, b]) | (top == forced)).all(),
        "prediction drift",
    )


def counts(pred, gold, labels):
    hit = pred == gold
    confusion = {}
    for t, name in zip(labels, ("equal", "unequal"), strict=True):
        x = pred[gold == t]
        confusion[name] = {
            "equal": int((x == labels[0]).sum()),
            "unequal": int((x == labels[1]).sum()),
            "other": int((~np.isin(x, labels)).sum()),
            "recall": float((x == t).mean()),
        }
    return {
        "hits": int(hit.sum()),
        "total": hit.size,
        "accuracy": float(hit.mean()),
        "strict": int(hit.all(1).sum()),
        "quartets": len(hit),
        "histogram": np.bincount(hit.sum(1), minlength=5).tolist(),
        "confusion": confusion,
        "edges": {k: int(hit[:, [i, j]].all(1).sum()) for k, (i, j) in EDGES.items()},
    }


def summarize(d, form, start):
    verify(d, form, start)
    labels = LABELS[form[0]]

    def subset(idx):
        m = d["margin"][idx].astype(float)
        return {
            "full": counts(d["top"][idx], d["gold"][idx], labels),
            "forced": counts(d["forced"][idx], d["gold"][idx], labels),
            "ties": int((m == 0).sum()),
            "mean_nll": float(d["nll"][idx].mean(dtype=float)),
            "interaction": float(((m[:, 0] + m[:, 3] - m[:, 1] - m[:, 2]) / 2).mean()),
        }

    row = subset(slice(None))
    full = row["full"]
    gates = {
        "full": full["hits"] >= 461,
        "forced": row["forced"]["hits"] >= 461,
        "strict": full["strict"] >= 77,
        **{c: full["confusion"][c][c] >= 218 for c in ("equal", "unequal")},
    }
    row.update(
        gates=gates,
        passed=all(gates.values()),
        by_order={k: subset(d["index"] % 4 == j) for j, k in enumerate(ORDERS)},
    )
    return row


def paired(data, key):
    def changes(before, after):
        return {
            "gained": int((~before & after).sum()),
            "lost": int((before & ~after).sum()),
            "difference": float(after.mean() - before.mean()),
        }

    demos = {}
    for family in ("Y", "S", "R"):
        x, y = (data[family + n] for n in ("0", "4"))
        a, b = x[key] == x["gold"], y[key] == y["gold"]
        demos[family] = {"accuracy": changes(a, b), "strict": changes(a.all(1), b.all(1))}
    reversal = {}
    for n in ("0", "4"):
        x, y = data["Y" + n], data["R" + n]
        flip = ((x[key] == YES) & (y[key] == NO)) | ((x[key] == NO) & (y[key] == YES))
        reversal[n] = {
            "both_correct": float(((x[key] == x["gold"]) & (y[key] == y["gold"])).mean()),
            "yes_no_flip": float(flip.mean()),
        }
    return {"four_minus_plain": demos, "reversal": reversal}


def screen(data):
    require(set(data) == set(FORMS), "six forms required")
    rows = {k: summarize(data[k], k, EXTENDED) for k in FORMS}

    def rank(k):
        full = rows[k]["full"]
        return full["strict"], full["hits"]

    # max retains the first equal key in table order.
    winner = max((k for k in FORMS if rows[k]["passed"]), key=rank, default=None)
    return {
        "rows": rows,
        "winner": winner,
        "full": paired(data, "top"),
        "forced": paired(data, "forced"),
    }


def recount(data, second):
    first = screen(data)
    winner = first["winner"]
    require(
        set(second) == ({winner} if winner else set()), "validation must contain only the winner"
    )
    validation = summarize(second[winner], winner, EXTENDED + COUNT) if winner else None
    outcome = "screen_miss"
    if winner:
        outcome = "format_pass" if validation["passed"] else "validation_miss"
    return {
        "decision": "stop_for_review",
        "interpretation": outcome,
        "winner": winner,
        "passed": outcome == "format_pass",
        "screen": first,
        "validation": validation,
    }
