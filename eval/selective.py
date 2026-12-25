"""Recount held-out selective panels from sealed logits, with no training dependency."""

import numpy as np

from data.c4 import LAWS
from slrn.selective import ARMS, AUX, PATHS

from .c4 import fraction, panel_metrics, predictions, reaches

PRIMARY = "3-256-cross-idle"


def joint(a, b):
    return {f"{i}{j}": int(((a == i) & (b == j)).sum()) for i in range(2) for j in range(2)}


def stratify(p, hits):
    q = p["query"]
    targets = p["targets"]
    locations = q[:, :, None] == p["keys"][:, None, :]
    if not (locations.sum(2) == 1).all():
        raise ValueError("query binding")
    counts = (q[:, :, None] == targets[:, None, :]).sum(2)
    result = {}
    buckets = {
        "key": q,
        "write": locations.argmax(2),
        "query": np.broadcast_to(np.arange(q.shape[1]), q.shape),
        "op_count": counts,
    }
    if (p["site"] >= 0).all():
        buckets["tail"] = np.broadcast_to((targets.shape[1] - 2 - p["site"])[:, None], q.shape)
    for name, x in buckets.items():
        total = np.bincount(x.ravel())
        correct = np.bincount(x[hits], minlength=len(total))
        result[name] = {"hits": correct.tolist(), "n": total.tolist()}
    return result


def metrics(p, law, z, paired):
    row, _ = panel_metrics(p, law, z, 0)
    pred, ties, hit = predictions(z, p[law])
    row["strata"] = stratify(p, hit)
    if not paired:
        return row, hit.all(1)
    n = len(z) // 2
    both = hit[:n] & hit[n:]
    change = p[law][:n] != p[law][n:]
    tie = ties[:n] | ties[n:]
    flip = (pred[:n] != pred[n:]) | tie
    strict = both.all(1)
    row.update(
        strict=fraction(strict),
        changed_both=fraction(both[change]),
        unchanged_items=fraction(np.stack((hit[:n], hit[n:]))[:, ~change]),
        unchanged_failures=fraction(flip[~change]),
        roles={},
    )
    for i, role in enumerate("ABC"[: z.shape[1]]):
        mask = p["query"][:n] == p["roles"][:n, i : i + 1]
        stable = mask & ~change
        row["roles"][role] = {
            "both": fraction(both[mask]),
            "changed_both": fraction(both[mask & change]),
            "failures": fraction(flip[stable]),
            "flips": fraction((flip & ~tie)[stable]),
            "ties": fraction(tie[stable]),
            "stable_wrong": fraction((~flip & ~both)[stable]),
            "unchanged_items": fraction(np.stack([hit[:n][stable], hit[n:][stable]])),
        }
    return row, strict


def diagnostics(p, law, raw, paired, cross):
    q = p["query"]
    base, delta = raw["norm"].T
    if (
        raw["norm"].shape != (len(q), 2)
        or raw["indexed_error"].shape != (len(q),)
        or np.any(raw["norm"] < 0)
        or raw["indexed_error"].max() > 1e-3
    ):
        raise ValueError("bank checks")
    info = {
        "max_norm_drift": float((delta[base > 0] / base[base > 0]).max(initial=0)),
        "zero_banks": int((base == 0).sum()),
        "zero_drift": float(delta[base == 0].max(initial=0)),
        "max_indexed_error": float(raw["indexed_error"].max()),
    }
    for key in ("terminal", "after"):
        x = raw[key]
        if x.shape[:2] != q.shape or x.ndim != 3:
            raise ValueError("read shape")
        if paired:
            left, right = np.split(x, 2)
            a, b = np.split(p[law], 2)
            diff = np.linalg.norm(left - right, axis=-1)[a == b]
            info[key] = {
                "n": len(diff),
                "max": float(diff.max(initial=0)),
                "rms": float(np.sqrt(np.mean(diff**2))) if len(diff) else None,
            }
    if np.any(raw["zero"]):
        raise ValueError("zero-bank logits")
    for mode in ("broadcast", "zero", "static"):
        z = raw[mode]
        _, _, hits = predictions(z, p[law])
        info[mode] = {"items": fraction(hits), "exact": fraction(hits.all(1))}
        if paired:
            strict = np.logical_and(*np.split(hits, 2)).all(1)
            info[mode]["strict"] = fraction(strict)
            if (mode == "static" or cross) and not np.array_equal(*np.split(z, 2)):
                raise ValueError("twin leakage")
            if cross and strict.any():
                raise ValueError("key-blind reassignment")
    return info


def gates(group, cyclic):
    failures = {k: [] for k in ("lookup", "cyclic", "single", "multi", "stability")}
    for law, rows in (("group", group), ("cyclic", cyclic)):
        for name, row in rows.items():
            n, l, kind = name.split("-", 2)
            if int(l) > 256:
                continue
            if l == "0":
                stage, metric, pct = "lookup", "items", 99
            elif law == "cyclic":
                stage, metric, pct = "cyclic", "items", 99
            else:
                stage, pct = ("single", 99) if n == "1" else ("multi", 95)
                metric = ("items" if n == "1" else "exact") if kind == "ordinary" else "strict"
                if kind.endswith("-idle") and row["roles"]["C"]["failures"]["hits"] > 10:
                    failures["stability"].append(name)
            if not reaches(row[metric], pct):
                failures[stage].append(law + "-" + name)
    return {"passed": not any(failures.values()), "misses": failures}


def verdict(checks, violations):
    if violations:
        return "review_commuting_pair"
    for arm in ARMS:
        miss = checks[arm]["misses"]
        if miss["lookup"] or miss["cyclic"]:
            return "inconclusive_control"
    if checks["SO4x3"]["misses"]["single"]:
        return "composition_miss"
    return "functional_pass" if checks["SO4x3"]["passed"] else "functional_miss"


def intervals(primary, plan):
    a = primary["SO4x3"].astype(int)
    delta = np.array([a - primary[k] for k in ("forced", "C")])
    rng = np.random.default_rng(plan["seed"] + 5)
    draws = []
    for i in range(0, plan["draws"], 100):
        indices = rng.integers(len(a), size=(min(100, plan["draws"] - i), len(a)))
        draws.append(delta[:, indices].mean(axis=2) * 100)
    bounds = np.percentile(np.concatenate(draws, axis=1), [2.5, 97.5], axis=1, method="linear")
    return {
        k: {
            "joint": joint(a, primary[k]),
            "gap_pp": float(delta[i].mean() * 100),
            "lo_pp": float(lo),
            "hi_pp": float(hi),
            "degenerate": bool(lo == hi),
        }
        for i, (k, (lo, hi)) in enumerate(zip(("forced", "C"), bounds.T, strict=True))
    }


def score(panels, load, plan):
    rows, summary, primary, checks, violations = {}, {}, {}, {}, {}
    for arm in ARMS:
        for law in LAWS:
            name = f"{arm}-{law}"
            raw = load(name)
            if set(raw) != {f"{k}.{mode}" for k in panels for mode in PATHS + AUX}:
                raise ValueError("final panels")
            rows[name] = {}
            for k, p in panels.items():
                n, l, kind = k.split("-", 2)
                paired = kind != "ordinary"
                z = {mode: raw[k + "." + mode] for mode in PATHS + AUX}
                row, a = metrics(p, law, z["learned"], paired)
                forced, b = metrics(p, law, z["forced"], paired)
                row["forced"] = forced
                row["joint"] = joint(a, b)
                row["checks"] = diagnostics(p, law, z, paired, kind.startswith("cross"))
                rows[name][k] = row
                if l in ("8", "32", "256"):
                    entry = {
                        "learned": fraction(a),
                        "forced": fraction(b),
                        "gap_pp": float(100 * (a.mean() - b.mean())),
                        "reserved_tail": 128 if paired and l == "256" else 0,
                    }
                    if kind.endswith("-idle"):
                        entry["idle_failures"] = [
                            r["roles"]["C"]["failures"] for r in (row, forced)
                        ]
                    summary.setdefault(f"{name}-{n}-{kind}", {})["L" + l] = entry
                if law == "group" and k == PRIMARY:
                    primary[arm] = a
                    if arm == "SO4x3":
                        primary["forced"] = b
                if name == "C-group" and kind.startswith("order"):
                    for path in ("learned", "forced"):
                        hits = predictions(z[path], p[law])[2]
                        half = len(hits) // 2
                        role = p["query"][:half] == p["roles"][:half, :1]
                        ix = np.flatnonzero((np.logical_and(*np.split(hits, 2)) & role).any(1))
                        if len(ix):
                            violations[k + "." + path] = ix.tolist()
        checks[arm] = gates(rows[arm + "-group"], rows[arm + "-cyclic"])
    return {
        "metrics": rows,
        "summary": summary,
        "gates": checks,
        "violations": violations,
        "primary_minus": intervals(primary, plan),
        "verdict": verdict(checks, violations),
    }


def render_summary(scores, plan):
    def entry(row):
        def count(x):
            return f"{x['hits']}/{x['n']}"

        gap = row["gap_pp"]
        text = f"{count(row['learned'])} vs {count(row['forced'])} ({gap:+.2f} pp)"
        if "idle_failures" in row:
            text += " · C failures " + " vs ".join(count(x) for x in row["idle_failures"])
        return text

    lines = [
        f"# Selective memory · {plan['mode']} {plan['seed']} · {scores['verdict']}",
        "",
        "Learned vs forced and learned minus forced. Each count requires all answers",
        "on the pair, or the whole bank for ordinary histories. C failures count",
        "idle-record flips or ties. C in the arm column denotes Complex.",
        "The pairs at L=256 reserve a common final 128 operations after the block.",
        "",
        "| Arm, law, load, panel | L=8 trained length | L=32 trained length | L=256 extrapolation |",
        "| --- | --- | --- | --- |",
    ]
    for name, row in sorted(scores["summary"].items()):
        cells = [entry(row[k]) for k in ("L8", "L32", "L256")]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(lines) + "\n"
