"""Disk-only, draw-free recount of the R-018 paired gates."""

import numpy as np

from .frozen_study import check


def interval(a):
    return np.quantile(a, [0.0125, 0.025, 0.975, 0.9875], method="inverted_cdf").tolist()


def summarize(x, draws):
    banks = x.reshape(draws.shape[1], -1)
    rates = banks.mean(1)
    dist = rates[draws].mean(1)
    return {
        "mean": float(x.mean()),
        "interval": interval(dist),
        "by_bank": rates.tolist(),
        "wins": int((x > 0).sum()),
        "losses": int((x < 0).sum()),
        "ties": int((x == 0).sum()),
    }


def retention(rows, resamples):
    a = np.asarray(rows)
    check(a.shape == (4, 32, 4) and np.isfinite(a).all(), "retention shape")
    dist = np.zeros((len(resamples), 2))
    for j in range(4):
        for start in range(0, len(dist), 5000):
            ix = slice(start, start + 5000)
            dist[ix] += a[j, resamples[ix, j], :2].mean(1) / 4
    nll, acc = map(interval, dist.T)
    means = a.mean((0, 1))
    return {
        "nll": nll,
        "accuracy_loss": acc,
        "means": means.tolist(),
        "books": a.mean(1).tolist(),
        "worst": a.max((0, 1)).tolist(),
        "passed": bool(nll[-1] <= 0.02 and acc[-1] <= 0.01 and means[2] <= 0.02),
    }


def controls(ev, common, arms, draws, book_draws):
    send = ev["send"]
    q = ev["query"]
    ids = np.array([x["id"] for x in q])
    gold = np.array([x["gold"] for x in q])
    perm = np.array([x["perm"] for x in q])
    hgold = np.array([x["gold"] for x in send])
    codes = np.array([x["code"] for x in send])
    opp = np.arange(len(q)) ^ 2
    check(
        len(q) == draws.shape[1] * 32
        and np.all(ids[opp] == (ids ^ 1))
        and np.all(np.bincount(ids, minlength=len(send)) == 8)
        and np.all(gold[opp] != gold),
        "panel",
    )
    h1 = np.array(common["data"]["H1"]["pred"]) == hgold
    check(np.array_equal(~h1[ids], common["invalid"]), "invalid chain mask")
    metrics = {"H1": summarize(h1, draws)}
    raw = {}

    def add(key, pred, target, mask=True):
        hits = (np.array(pred) == target) & mask
        x = hits.reshape(-1, 2, 2)
        raw[key] = {
            "copy": x[:, :, 0].reshape(-1).astype(int),
            "category": x[:, :, 1].reshape(-1).astype(int),
            "joint": x.all((1, 2)).astype(int),
        }
        metrics[key] = {k: summarize(a, draws) for k, a in raw[key].items()}
        metrics[key]["endpoints"] = int(x.all(2).sum())
        metrics[key]["categories"] = {}
        for label in sorted({s["label"] for s in send}):
            ix = np.array([send[i]["label"] == label for i in ids[::2]])
            metrics[key]["categories"][label] = x.reshape(-1, 2)[ix].sum(0).tolist()
        pairs = {}
        for j, hit in enumerate(raw[key]["joint"]):
            pair = "/".join(sorted(send[i]["label"] for i in ids[4 * j : 4 * j + 4 : 2]))
            entry = pairs.setdefault(pair, [0, 0])
            entry[0] += int(hit)
            entry[1] += 1
        metrics[key]["pairs"] = pairs

    for key in ("N", "GOLD", "ORACLE", "CHAIN"):
        add(key, common["data"][key]["pred"], gold, h1[ids] if key == "CHAIN" else True)

    def lb(key, metric="joint"):
        return metrics[key][metric]["interval"][0]

    def delta(a, b):
        key = a + "-" + b
        metrics[key] = {k: summarize(x - raw[b][k], draws) for k, x in raw[a].items()}
        return key

    g = delta("GOLD", "N")
    integrity = (
        metrics["H1"]["interval"][0] >= 0.9
        and lb("ORACLE") >= 0.7
        and lb("GOLD") >= 0.5
        and lb("CHAIN") >= 0.7
        and all(
            lb("GOLD", k) >= 0.8 and lb("CHAIN", k) >= 0.8 and lb(g, k) > 0
            for k in ("category", "copy")
        )
    )
    decisions = {}
    relations = {}
    for name in sorted(arms):
        res = arms[name]
        data = res["data"]
        z = np.array(res["checks"])
        check(
            len(z) == len(q) and all(len(set(z[ids == i])) == 1 for i in range(len(send))),
            "eight-way reuse",
        )
        for key in ("wrong", "null"):
            expect = data["main" if key == "wrong" else key]
            for field in ("digest", "pred"):
                check(
                    np.array_equal(np.array(expect[field])[opp], data[key][field]), key + " reorder"
                )
        for key, row in data.items():
            add(name + "/" + key, row["pred"], perm if key == "perm" else gold)
        a = name + "/main"
        add(name + "/swapped", data["wrong"]["pred"], gold[opp])
        null = name + "/null"
        quartets = raw[null]["joint"]
        complete = int(quartets.reshape(-1, 4).all(1).sum())
        metrics[null]["both_endpoints_correct"] = complete
        check(quartets.sum() == 0 and complete == 0, "NULL hits")
        if name == "C":
            check(data["closed"] == data["absent"], "closed")
            for key in ("11", "19", "untyped", "all", "closed", "swap11", "swap19"):
                delta(a, name + "/" + key)
            delta("C/11", "C/19")
        novel = res["code"]
        swap = np.arange(len(send)) ^ 1
        check(
            all(
                np.array_equal(np.asarray(novel["main"][k])[swap], novel["wrong"][k])
                for k in ("pred", "digest")
            ),
            "relation reorder",
        )
        for key, value in novel.items():
            hits = np.array(value["pred"]) == (codes[swap] if key == "wrong" else codes)
            if key == "CHAIN":
                hits &= h1
            relations[name + "/" + key] = {
                "endpoints": summarize(hits, draws),
                "both": summarize(hits.reshape(-1, 2).all(1), draws),
            }
        prose = retention(res["retention"], book_draws)
        if name != "L":
            check(not np.any(res["retention"]), "record bypass")
        cat = raw[a]["category"]
        joint = raw[a]["joint"]
        errors = int((~cat.astype(bool).reshape(-1, 2).all(1)).sum())
        misses = int(len(joint) - joint.sum())
        old = int(raw[name + "/wrong"]["joint"].sum())
        chain = delta(a, "CHAIN")
        rivals = ["N", name + "/absent", name + "/head", name + "/cue"]
        if name == "C":
            rivals += ["C/28", "C/type"]
        gains = [lb(delta(a, key)) for key in rivals]
        checks = {
            "retention": prose["passed"],
            "legacy": lb(a, "copy") >= 0.8
            and lb(a, "category") >= 0.8
            and lb(a) >= 0.7
            and lb(name + "/perm") >= 0.7
            and lb(chain) > -0.15
            and old < 12,
            "swapped": lb(name + "/swapped") >= 0.7 and old < 12,
            "rivals": min(gains) > 0,
            "dominance": not (errors >= 36 and 4 * errors >= 3 * misses),
        }
        if name != "B":
            baseline = delta(a, "B/main")
            checks.update(
                joint=int(joint.sum() - raw["B/main"]["joint"].sum()) >= 12 and lb(baseline) > 0,
                category=int(cat.sum() - raw["B/main"]["category"].sum()) >= 12
                and lb(baseline, "category") > 0,
                copy=lb(baseline, "copy") >= -0.02,
            )
        decisions[name] = {
            "checks": checks,
            "passed": all(checks.values()),
            "retention": prose,
            "old": old,
            "errors": errors,
            "misses": misses,
            "text_gain": lb(chain) > 0,
        }
    return {
        "integrity": integrity,
        "decisions": decisions,
        "metrics": metrics,
        "relations": relations,
    }


def validation(row):
    a, b, g = (np.asarray(row[k]) for k in ("pred", "wrong", "gold"))
    check(
        len(a) == 160 and np.array_equal(a.reshape(-1, 4)[:, [1, 2, 3, 0]].ravel(), b),
        "validation reorder",
    )
    valid = bool((a == g).sum() >= 80 and (b == g).sum() < 16)
    check(row["valid"] == valid, "validation")
    return valid


def decide(result, fits, smoke):
    valid = {k: validation(v) for k, v in fits.items()}
    if not smoke:
        check(result["integrity"] and valid["B"], "shared controls or baseline")
    for name in ("C", "L"):
        if name not in fits:
            return "RUN_L"
        dec = result["decisions"][name]
        if valid[name] and dec["passed"] and not smoke:
            return name + ("_OVER_TEXT" if dec["text_gain"] else "_DELIVERS")
    return "SMOKE" if smoke else "CLOSE_BOTH"
