"""Audit the archived I-038 receipt offline. No generator, models or ledger access."""

import gzip
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = ("E3", "E2", "D4", "Q8", "T0", "T1")
VIEWS = ("table", "ordered", "scalar", "duplicate", "named", "shuffled")
LEARNED = ("hae", "gru", "kernel")
ARMS = (*LEARNED, "exact", "rpni", "completion", "forced", "partial")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rank(v):
    bands = list(v["counts"].values())
    floor = min(h / n / g for pair in bands for (h, n), g in zip(pair, (0.95, 0.9), strict=True))
    return (
        v["false"],
        -floor,
        -sum(h for pair in bands for h, _ in pair),
        v["cpu"],
        v["bytes"],
        v["grid"],
        v["cut"],
    )


def verify():
    receipt = HERE / "formal.json"
    check(
        digest(receipt) == "e4296b7f4ffd7185316284ac73979f3728633a4adca621ad8c3262aaacfe0c9e",
        "formal digest",
    )
    r = json.loads(receipt.read_text())
    check(
        r["complete"] and r["mode"] == "formal" and r["blocks"] == 8 and r["seed"] == 891849, "run"
    )
    pins = r["pins"]
    check(pins["split"]["held"] == [891851, 8] and pins["threads"] == 1, "split")
    check(digest(ROOT / "docs/plan/orl-1.md") == pins["design"], "design")
    for k, h in pins["sources"].items():
        check(digest(ROOT / "slrn" / k) == h, k)
    for k in ("freeze.json", "paired.jsonl.gz", "cv.jsonl.gz"):
        check(digest(HERE / k) == r["artifacts"][k]["sha256"], k)
    freeze = json.loads((HERE / "freeze.json").read_text())
    check(
        r["freeze_sha256"] == digest(HERE / "freeze.json")
        and all(r[k] == v for k, v in freeze.items()),
        "freeze",
    )
    check(set(r["development"]["worlds"]).isdisjoint(r["sealed"]["worlds"]), "clean overlap")
    check(
        max(r["total"].values()) < 3600
        and all(max(r["times"][k].values()) < n for k, n in pins["caps"].items()),
        "caps",
    )
    grid = list(product(LEARNED, range(4), [0, 0.5, 0.9, 0.99]))
    check(
        sorted((v["arm"], v["grid"], v["cut"]) for v in r["validation"]) == sorted(grid),
        "validation grid",
    )
    selected = {}
    for m in LEARNED:
        rows = [v for v in r["validation"] if v["arm"] == m]
        selected[m] = min(rows, key=rank)
        for v in rows:
            check(
                sum(n for pair in v["counts"].values() for h, n in pair) == 60912,
                "validation denominator",
            )
            if v["cut"] == 0:
                print(m, v["grid"], "cut zero", f"{-rank(v)[2] / 60912:.3%}", v["false"], "vetoes")
    check(
        selected == freeze["selection"]
        and min(LEARNED, key=lambda m: rank(selected[m])) == freeze["nominee"],
        "selection",
    )
    fits = list(product(LEARNED, range(4), range(4))) + [
        (m, 4, selected[m]["grid"]) for m in LEARNED
    ]
    check(
        sorted(fits)
        == sorted((x["arm"], x["fold"], x["grid"]) for x in r["attempts"] if x["complete"])
        and len(r["attempts"]) == 51,
        "fit grid",
    )
    for a in r["attempts"]:
        check(a["examples"] == (13824 if a["fold"] == 4 else 10368), "training size")
        check(
            a["centers"] == 512
            if a["arm"] == "kernel"
            else a["updates"] == (500, 1000)[a["grid"] % 2],
            "training work",
        )
    table = {}
    with gzip.open(HERE / "paired.jsonl.gz") as stream:
        for line in stream:
            v = json.loads(line)
            key = tuple(v[k] for k in ("block", "case", "budget", "group", "other"))
            check(key not in table, "duplicate pair")
            table[key] = v
    keys = set(product(range(8), CASES, (32, 64, 128), ("d1", "fixed"), VIEWS))
    check(set(table) == keys, "paired coverage")
    for (i, c, b, g, v), row in table.items():
        ref = table[i, c, b, g, "ordered"]
        check(
            row["n"] == (6 if g == "d1" else 846)
            and row["common"] + row["gained"] == ref["common"],
            "support",
        )
        for m in ARMS:
            a = row["correct"][m]
            check(a["ordered"] == ref["correct"][m]["other"], "paired denominator")
            check(
                0 <= a["common_other"] <= row["common"]
                and 0 <= a["other"] - a["common_other"] <= row["lost"],
                "paired hits",
            )
        if c.startswith("T") and b == 64 and g == "d1" and v in ("scalar", "duplicate", "shuffled"):
            t = r["twins"][i][c + "-" + v]
            check(
                (t["gain"], t["loss"], t["correct"])
                == (row["gained"], row["lost"], row["correct"]),
                "twins",
            )
            check(row["lost"] == 0, "twin loss")
    for c, v in product(("T0", "T1"), ("scalar", "duplicate", "shuffled")):
        print(c, v, [table[i, c, 64, "d1", v]["gained"] for i in range(8)])
    paired = all(
        sum(table[i, c, 64, "d1", v]["gained"] for c in ("T0", "T1")) > 0
        for i, v in product(range(8), ("scalar", "duplicate", "shuffled"))
    )
    check(
        not paired and not r["information"] and not r["information_both_members"],
        "information gate",
    )
    for group in ("d1", "fixed"):
        rows = [table[i, c, 64, group, "ordered"] for i, c in product(range(8), CASES)]
        check(
            all(x["n"] == x["common"] == x["correct"]["exact"]["ordered"] for x in rows),
            "primary support",
        )
        print(
            group,
            sum(x["common"] for x in rows),
            {m: sum(x["correct"][m]["ordered"] for x in rows) for m in ARMS},
        )
    v = r["verdict"]
    winners = [
        m
        for m in ARMS
        if len(v["arms"][m]["blocks"]) >= 7
        and not v["arms"][m]["veto"]
        and not v["arms"][m]["unstable"]
    ]
    check(
        v["support"] == list(range(8))
        and winners == v["winners"] == ["exact"]
        and v["status"] == "B"
        and v["stop"]
        and not v["transfer_authorized"],
        "decision",
    )
    audit_scores(r, table)
    print("I-038 receipt consistent")


def audit_scores(r, table):
    primary = HERE / "primary.jsonl.gz"
    check(
        digest(primary) == "d1ce9371e3bbd0e1fa5555ee26cecec5b9237620ffeb9327c8f84d48fb6af1ba",
        "primary digest",
    )
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        check(digest(path) == r["artifacts"]["scores.jsonl.gz"]["sha256"], "scores digest")
        with gzip.open(path) as source, gzip.open(primary) as subset:
            keep = (line for line in source if json.loads(line)[0][2:4] == [64, "ordered"])
            check(all(a == b for a, b in zip(keep, subset, strict=True)), "score extract")
    seen = set()
    with gzip.open(HERE / "cv.jsonl.gz") as stream:
        for line in stream:
            key, _, _, ends, _ = json.loads(line)
            check(tuple(key) not in seen, "duplicate validation key")
            seen.add(tuple(key))
            if key[1] in CASES:
                check(
                    sum(x >= 0 for x in ends[:846]) == (846 if key[-1] == 0 else 0),
                    "validation coverage",
                )
    check(len(seen) == 6912, "validation coverage")
    labels = ("base", "action", "state")
    plants = (
        "alias",
        "wrong",
        "rank3",
        "repeat",
        "conflict",
        "outside",
        "outside_hidden",
        "shuffle",
    )
    view = {}
    with gzip.open(primary) as stream:
        for line in stream:
            (i, c, b, v, l), m, y, rule, t = json.loads(line)
            key = i, c, l, m
            check(key not in view and (b, v) == (64, "ordered"), "primary key")
            view[key] = y, rule, t
    expected = {
        (i, c, l, m)
        for i, c, l, m in product(range(8), (*CASES, *plants), labels, (*ARMS, "gf2"))
        if m != "gf2" or c not in ("D4", "Q8", "T0", "T1")
    }
    check(set(view) == expected, "primary coverage")
    totals = defaultdict(Counter)
    ok = {m: set(range(8)) for m in ARMS}
    details = defaultdict(Counter)
    for (i, c, l, m), (y, law, t) in view.items():
        stats = details[m]
        stats["unstable"] += int(not t["stable"])
        if c in plants:
            if c not in ("outside_hidden", "shuffle"):
                stats["veto"] += y["all"]["wrong"]
            continue
        stats["wrong"] += y["all"]["wrong"] + y["witness"]["wrong"]
        stats["veto"] += y["all"]["disputed"] + y["witness"]["disputed"]
        stats["complete_valid"] += int(law["valid"])
        stats["zero_times"] += t["five"].count(0)
        data = y["groups"]
        hits = answered = 0
        acc = []
        for band, depths in (("short", range(1, 9)), ("long", (16, 32, 64))):
            rows = [data[str(d)] for d in depths]
            check(all(x["identified"] == x["n"] > 0 for x in rows), "depth support")
            n = sum(x["identified"] for x in rows)
            h = sum(x["correct"] for x in rows)
            a = sum(x["answered"] for x in rows)
            hits += h
            answered += a
            acc.append(h / n)
            if l == "base":
                totals[m][band] += h
        if m == "gf2":
            check(acc == [1.0, 1.0] and t["stable"], "GF2")
        elif acc[0] < 0.95 or acc[1] < 0.90:
            ok[m].discard(i)
        if m in LEARNED:
            check(checked_empty(y, answered), "learned refusal")
        if l == "base":
            totals[m].update(
                d1=data["1"]["correct"],
                answered=answered,
                correct=hits,
                identity=data["identity"]["correct"],
                witnesses=y["witness"]["correct"],
                paths=y["trajectory"]["correct"],
                direct=y.get("recurrent", {}).get("correct", 0),
            )
            if m != "gf2":
                for g, val in (("d1", data["1"]["correct"]), ("fixed", hits)):
                    check(
                        table[i, c, 64, g, "ordered"]["correct"][m]["ordered"] == val,
                        "pair vs scores",
                    )
    for m in ARMS:
        rec = r["verdict"]["arms"][m]
        check(rec["blocks"] == sorted(ok[m]), "shared blocks")
        for field in ("veto", "unstable", "complete_valid", "wrong"):
            check(rec[field] == details[m][field], m + " " + field)
    for m in (*ARMS, "gf2"):
        print(m, dict(totals[m]), dict(details[m]))


def checked_empty(y, answered):
    return not answered and y["groups"]["identity"]["correct"] == 2


if __name__ == "__main__":
    verify()
