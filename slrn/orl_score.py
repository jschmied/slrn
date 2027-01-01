"""ORL-1 private audits, decision accounting and paired comparisons."""

import hashlib
import json
from dataclasses import dataclass
from statistics import median
from time import process_time as cpu

import numpy as np

from . import orl_exact as ex
from . import orl_learn as learn
from . import orl_mask as mask
from . import orl_passive as passive
from . import orl_queries as query
from . import orl_world as world
from .frozen_study import check
from .orl_data import PRIMARY, A, X, compatible, direct, names, rename_table

ARMS = ("exact", *passive.METHODS, *learn.ARMS)
LABELS = ("base", "action", "state")
LOADS = (1, 4, 16, 64, 256, 1024)
DIAGNOSTIC = ("outside_hidden", "shuffle")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def equal(x, y):
    return all(np.array_equal(a, b) for a, b in zip(x, y, strict=True))


@dataclass
class Sample:
    block: int
    case: str
    tag: tuple
    calls: list
    gold: tuple
    versions: list
    hidden: np.ndarray
    truth: bytes

    @property
    def clean(self):
        return self.case in world.CASES


def make_block(root, stage, block):
    cases = world.cases(root, stage, block)
    decks = {k: world.deck(c) for k, c in cases.items()}
    mask.twins(cases, decks)
    items = []
    manifest = {}
    for k, c in cases.items():
        queries = query.Queries(world.queries(c))
        labels = [(X, A), (X, c.action), (c.state, A)]
        tests = [(queries.rename(p, q), names(np.argsort(p))) for p, q in labels]
        truth = c.table[None]
        hidden = query.predict(truth, queries)
        check(equal(hidden, mask.reference(truth, queries)), "oracle")
        entry = {
            "world": digest(c.table.tolist()),
            "metadata": c.meta,
            "queries": digest(queries.rows),
            "labels": labels,
            "packets": {},
        }
        manifest[k] = entry
        for tag, raw in decks[k].items():
            v = mask.versions(raw)
            mask.truth_check(c, raw, v)
            gold = mask.reference(v, queries)
            calls = []
            for (p, q), (test, back) in zip(labels, tests, strict=True):
                packet = raw.rename(p, q)
                rows = packet.rows
                packet = packet.canonical()
                for order in (rows[::-1], rows[5:12] + rows[:5] + rows[12:]):
                    check(packet == packet._replace(rows=order).canonical(), "canonicalization")
                target = mask.versions(packet)
                check(
                    mask.key(target) == mask.key([rename_table(t, p, q) for t in v]),
                    "mask transport",
                )
                alt = ex.enumerate_rules(packet)
                check(mask.key(alt) == mask.key(target), "candidate membership")
                if packet.family == "E":
                    check(mask.key(ex.gf2(packet)) == mask.key(target), "GF2 disagreement")
                check(equal(query.predict(alt[::-1], test, back), gold), "consensus disagreement")
                calls.append((packet, test, back))
            entry["packets"]["{}-{}".format(*tag)] = {
                "packet": digest(raw),
                "support": len(v),
                "mask": digest([a.tobytes().hex() for a in gold]),
            }
            items.append(
                Sample(block, k, tag, calls, gold, mask.key(v), hidden[0], c.table.tobytes())
            )
    # Shuffle outside the submitted interface. Neither identifiers nor test inputs
    # are included in the packets passed to acquisition.
    world.rng(root, stage, block, 8).shuffle(items)
    return items, manifest


def stats(y, p):
    fixed = y >= 0
    committed = p >= 0
    good = fixed & (p == y)
    n = int(fixed.sum())
    hits = int(good.sum())
    answers = int(committed.sum())
    return {
        "n": len(y),
        "identified": n,
        "correct": hits,
        "accuracy": hits / n if n else None,
        "ambiguous": int((y == -1).sum()),
        "inconsistent": int((y == -2).sum()),
        "disputed": int(((~fixed) & committed).sum()),
        "wrong": answers - hits,
        "answered": answers,
        "coverage": answers / len(y) if len(y) else None,
        "risk": 1 - hits / answers if answers else None,
    }


def bands(q):
    return [slice(0, q.groups["8"].stop), slice(q.groups["16"].start, q.groups["64"].stop)]


def assess(sample, pred):
    y, path, wit = sample.gold
    e, t, g = pred
    packet, q, _ = sample.calls[0]
    groups = {k: stats(y[ix], e[ix]) for k, ix in q.groups.items()}
    # A path is determined only when all its non-padding positions agree.
    known = ~((path == -1) | (path == -2)).any(0)
    full = ~((t == -1) | (t == -2)).any(0)
    trajectory = stats(
        np.where(known, 1, -1 if sample.versions else -2),
        np.where(full, (t == path).all(0).astype(int), -1),
    )
    sets = stats(wit, g)
    allrows = stats(y, e)
    clean = sample.clean
    score = [stats(y[s], e[s]) for s in bands(q)] if clean else []
    right = sum(d["correct"] for d in score) if clean else allrows["correct"]
    disputed = allrows["disputed"] + sets["disputed"]
    veto = disputed if clean else (0 if sample.case in DIAGNOSTIC else allrows["wrong"])
    return {
        "groups": groups,
        "trajectory": trajectory,
        "witness": sets,
        "all": allrows,
        "bands": score,
        "paid_per_correct": packet.paid() / right if right else None,
        "hidden_matches": int((sample.hidden == e).sum()),
        "hidden_wrong": int(((sample.hidden != e) & (e >= 0)).sum()),
        "veto": veto,
        "supported": clean and all(groups[str(d)]["identified"] for d in world.DEPTHS),
    }


def acquire(method, p, models):
    t = cpu()
    p = p.canonical()
    guard = direct(p) is None
    probabilities = None
    if guard:
        rule = passive.blank()
    elif method == "exact":
        rule = ex.enumerate_rules(p)
    elif method == "gf2":
        rule = ex.gf2(p)
    elif method in passive.METHODS:
        rule = passive.tables(p, method)
    else:
        model, cut = models[method]
        probabilities = learn.distribution(method, model, p)
        rule = learn.decode(probabilities, cut)
    elapsed = cpu() - t
    t = cpu()
    # Typed bounds check only. Never filter a prediction using the scoring prior.
    check(
        rule.dtype == np.int8 and rule.shape[1:] == (8, 3) and np.all((rule >= -1) & (rule < 8)),
        "bad submission",
    )
    verify = cpu() - t
    return rule, {
        "acquire": elapsed,
        "verify": verify,
        "syntactic_reject": guard,
        "confidence": None if probabilities is None else probabilities.max(-1).ravel().tolist(),
        "rule": rule.tobytes().hex(),
        "decoded_bytes": rule.nbytes,
        "raw_bytes": rule.nbytes + (0 if probabilities is None else 24 * 4),
        "packet_bytes": len(json.dumps(p).encode()),
        "serialized_submission": len(
            json.dumps(
                [
                    rule.tobytes().hex(),
                    None if probabilities is None else probabilities.max(-1).ravel().tolist(),
                ]
            ).encode()
        ),
        "paid": p.paid(),
        "inputs": p.inputs(),
    }


def inspect_rule(method, p, rule):
    t = np.full((8, 3), -1, np.int8)
    if len(rule):
        t = np.where((rule == rule[0]).all(0), rule[0], -1).astype(np.int8)
    complete = bool((t >= 0).all())
    readout = ex.describe_xor(t, p.e) if complete and p.family == "E" else None
    multi = sum(len(r.word) > 1 for r in p.rows)
    count = sum(r.kind == "total" for r in p.rows)
    unused = 0
    if method in learn.ARMS:
        unused = len(p.rows)  # no explicit constraint verification
    elif method == "forced" and len(rule):
        unused = len(p.rows) - len(passive.resolved(t, p).rows)
    elif method in passive.METHODS and not complete:
        unused = count if method == "rpni" else multi + count
    return t, {
        "defined": int((t >= 0).sum()),
        "complete": complete,
        "compatible": complete and compatible(t, p),
        "ambiguity_proof": method in ("exact", "gf2") and len(rule) > 1,
        "xor": readout,
        "unused_checks": unused,
        "search": len(ex.catalog(p.family))
        if method == "exact"
        else 5040
        if method == "gf2"
        else None,
    }


def benchmark(rules, q):
    times = {m: [] for m in rules}
    if "64" not in q.groups:
        return times
    x, w = q.rows[q.groups["64"].start]
    for i in range(5):
        for m in list(rules) if i % 2 == 0 else reversed(rules):
            t = cpu()
            query.single(rules[m], x, w)
            times[m].append(cpu() - t)
    return times


def evaluate(sample, models, fit, raw, score):
    original = {}
    base_table = {}
    pred_base = {}
    summary = {}
    for label, (p, q, back) in zip(LABELS, sample.calls, strict=True):
        ids = [sample.block, sample.case, *sample.tag, label]
        rules = {}
        records = {}
        for method in (*ARMS, *(("gf2",) if p.family == "E" else ())):
            rules[method], records[method] = acquire(method, p, models)
        times = benchmark(rules, q)
        for method, rule in rules.items():
            r = records[method]
            t = cpu()
            pred = query.predict(rule, q, back)
            execution = cpu() - t
            diag = None
            if method in ("hae", "gru") and not r["syntactic_reject"]:
                diag = np.asarray((*back, -1), np.int8)[learn.recurrent(models[method][0], p, q)]
            raw(
                [
                    ids,
                    method,
                    r,
                    [a.tobytes().hex() for a in pred],
                    None if diag is None else diag.tolist(),
                ]
            )
            if method in ("exact", "gf2"):
                check(equal(pred, sample.gold), "paid solver disagreement")
            tmap, detail = inspect_rule(method, p, rule)
            result = assess(sample, pred)
            if diag is not None:
                result["recurrent"] = stats(sample.gold[0], diag)
            if label == "base":
                original[method] = pred
                pred_base[method] = pred[0]
            stable = equal(original[method], pred)
            detail.update(valid=False, truth_match=False)
            if len(rule):
                # Transport the entire decoded map for offline checks.
                xmap = np.argsort(back)
                amap = A
                if label == "action":
                    amap = tuple(q.rows[i][1][0] for i in range(3))
                table = np.array((*back, -1), np.int8)[tmap[np.ix_(xmap, amap)]]
                if label == "base":
                    base_table[method] = table
                detail["map_stable"] = np.array_equal(table, base_table.get(method))
                detail.update(
                    valid=table.tobytes() in sample.versions,
                    truth_match=table.tobytes() == sample.truth,
                )
            detail["readout_bytes"] = (
                len(json.dumps(detail["xor"]).encode()) if detail["xor"] else 0
            )
            deploy = {}
            total = {}
            if times[method]:
                deploy = {
                    str(n): r["acquire"] + r["verify"] + n * median(times[method]) for n in LOADS
                }
                total = {key: v + fit.get(method, 0.0) for key, v in deploy.items()}
            score(
                [
                    ids,
                    method,
                    result,
                    detail,
                    {
                        "stable": stable,
                        "execution": execution,
                        "five": times[method],
                        "deploy": deploy,
                        "total": total,
                    },
                ]
            )
            if sample.tag == PRIMARY:
                summary[method, label] = {
                    "stable": stable,
                    "veto": result["veto"],
                    "supported": result["supported"],
                    "accuracy": [s["accuracy"] for s in result["bands"]],
                    "cost": total.get("64", 0.0),
                    "wrong": result["all"]["wrong"] + result["witness"]["wrong"],
                    "correct": [s["correct"] for s in result["bands"]],
                    "valid": detail["valid"],
                }
    return pred_base, summary


def contrast(items, preds, write):
    """Fixed denominator, identified support and intersection by budget and view."""
    by_key = {(s.case, s.tag): s for s in items if s.clean}
    info = {}
    for (case, tag), s in by_key.items():
        budget, view = tag
        paired = (budget, "ordered")
        primary = by_key[case, paired]
        q = s.calls[0][1]
        for group, sl in [("d1", q.groups["1"]), ("fixed", slice(0, q.groups["64"].stop))]:
            a, b = primary.gold[0][sl], s.gold[0][sl]
            both = (a >= 0) & (b >= 0)
            gain, loss = int(((a >= 0) & (b < 0)).sum()), int(((a < 0) & (b >= 0)).sum())
            check(np.array_equal(a[both], b[both]), "common truth")
            changes = {}
            for arm, x in preds[case, paired].items():
                y = preds[case, tag][arm]
                ca, cb = (a >= 0) & (a == x[sl]), (b >= 0) & (b == y[sl])
                changes[arm] = {
                    "ordered": int(ca.sum()),
                    "other": int(cb.sum()),
                    "common_ordered": int(ca[both].sum()),
                    "common_other": int(cb[both].sum()),
                }
            write(
                {
                    "block": s.block,
                    "case": case,
                    "budget": budget,
                    "other": view,
                    "group": group,
                    "n": len(a),
                    "common": int(both.sum()),
                    "gained": gain,
                    "lost": loss,
                    "correct": changes,
                }
            )
            if (
                group == "d1"
                and case.startswith("T")
                and budget == 64
                and view in ("scalar", "duplicate", "shuffled")
            ):
                info[case + "-" + view] = {
                    "gain": gain,
                    "loss": loss,
                    "passed": gain > 0 and loss == 0,
                    "correct": changes,
                }
    return info


def verdict(blocks, nominee, smoke):
    check(len(blocks) == (1 if smoke else 8), "missing blocks")

    def rows(block, arm, clean=True):
        return [
            block[k][arm, l]
            for k in (*world.CASES, *world.PLANTS)
            if not clean or k in world.CASES
            for l in LABELS
        ]

    def supported(b):
        return all(r["supported"] for r in rows(b, "exact"))

    support = [i for i, b in enumerate(blocks) if supported(b)]
    results = {}
    for m in ARMS:
        allrows = [r for b in blocks for r in rows(b, m, False)]
        ok = [
            i
            for i in support
            if all(r["accuracy"][0] >= 0.95 and r["accuracy"][1] >= 0.9 for r in rows(blocks[i], m))
        ]
        veto = sum(r["veto"] for r in allrows)
        unstable = sum(not r["stable"] for r in allrows)
        results[m] = {
            "blocks": ok,
            "veto": veto,
            "unstable": unstable,
            "passed": len(ok) >= 7 and veto == unstable == 0,
            "complete_valid": sum(r["valid"] for b in blocks for r in rows(b, m)),
            "wrong": sum(r["wrong"] for b in blocks for r in rows(b, m)),
        }
    if smoke or len(support) < 7 or not results["exact"]["passed"]:
        return {"status": "smoke" if smoke else "invalid", "support": support, "arms": results}
    winners = [m for m in ARMS if results[m]["passed"]]
    strongest = min(
        (m for m in ARMS if m != nominee),
        key=lambda m: (
            not results[m]["passed"],
            results[m]["veto"],
            results[m]["wrong"],
            -sum(sum(r["correct"]) for b in blocks for r in rows(b, m)),
            sum(r["cost"] for b in blocks for r in rows(b, m)),
        ),
    )
    controls = [m for m in winners if m not in learn.ARMS]
    dominant = []
    for m in winners:
        if m == nominee:
            continue
        matched = []
        strict = []
        ties = []
        for i in set(results[m]["blocks"]) & set(results[nominee]["blocks"]):
            b = blocks[i]
            pairs = list(zip(rows(b, m), rows(b, nominee), strict=True))
            delta = [
                a - c for r, s in pairs for a, c in zip(r["accuracy"], s["accuracy"], strict=True)
            ]
            delta.extend(s["cost"] - r["cost"] for r, s in pairs)
            delta.extend(
                s["veto"] - r["veto"]
                for r, s in zip(rows(b, m, False), rows(b, nominee, False), strict=True)
            )
            if min(delta) >= 0:
                matched.append(i)
                (strict if max(delta) > 0 else ties).append(i)
        results[m].update(no_worse=sorted(matched), strict=sorted(strict), ties=sorted(ties))
        if len(matched) >= 7 and strict:
            dominant.append(m)
    return {
        "status": "A" if nominee in winners else "B" if controls else "C",
        "support": support,
        "arms": results,
        "winners": winners,
        "strongest_alternative": strongest,
        "nonoracle": [m for m in winners if m != "exact"],
        "exploratory": [m for m in winners if m in learn.ARMS and m != nominee],
        "dominance": dominant,
        "stop": nominee not in winners or bool(set(dominant) & set(controls)),
        "transfer_authorized": False,
    }
