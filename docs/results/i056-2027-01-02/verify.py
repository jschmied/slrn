"""Independent I-056 audit. Run with Python 3.12 from any directory."""

import json
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = "5d20541b1bc5055a25e135c056b74bec7da04363e50eaffbdd2bd5bcfdc9b64e"
LAYOUTS = [[3, 6, 0, 4, 2, 7, 5, 1], [4, 1, 7, 3, 2, 6, 0, 5], [2, 0, 6, 5, 7, 1, 3, 4]]
X = range(8)
ARMS = ("transfer", "contrast", "scratch")


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def check(ok, label):
    if not ok:
        raise ValueError(label)


# Sylvester recursion, independent of the simulator's bit parity implementation.
def matrix():
    h = [[1]]
    for _ in range(4):
        h = [r + r for r in h] + [r + [-v for v in r] for r in h]
    return h


H = matrix()


def obs(i, j):
    return [x + y for x, y in zip(H[i], H[8 + j], strict=True)]


def audit_source(d):
    samples = [[obs(i, i), obs(i, (i + 1) % 8)] for i in X]
    check(sha256(encode(samples)).hexdigest() == d["source_sha256"], "source")
    cols, k, weights = d["source"]["model"]
    diffs = d["source"]["differences"]
    check(len(set(cols)) == len(cols) == 15 and k > 0, "fit")
    check(diffs == [[y - x for x, y in zip(a, b, strict=True)] for a, b in samples], "differences")
    for i, j in product(X, repeat=2):
        z = obs(i, j)
        check(
            [sum(z[c] * w for c, w in zip(cols, row, strict=True)) for row in weights]
            == [k * int(t == i) for t in X],
            "linear reader",
        )
        scores = [sum(u * v for u, v in zip(z, row, strict=True)) for row in diffs]
        check(scores.index(min(scores)) == j and scores.count(min(scores)) == 1, "contrast reader")


def compose(a, b):
    return [b[t] for t in a]


def certify(r, truth):
    c = r["certificate"]
    raw = bytes.fromhex(c["direct_hex"])
    tables = [list(raw[4:12]), list(raw[12:])]
    check(raw[:4] == b"AG\x01\x00" and tables == truth, "direct encoding")
    # Enumerate words in length and lexicographic order, retaining the first path.
    goals = [[None] * 8 for _ in X]
    count = 0
    for length in range(7):
        for word in product((0, 1), repeat=length):
            endpoints = list(X)
            for op in word:
                endpoints = compose(endpoints, truth[op])
            for start, end in enumerate(endpoints):
                y = start
                for op in word:
                    y = raw[4 + 8 * op + y]
                check(y == end, "word")
                count += length >= 2
                if goals[start][end] is None:
                    goals[start][end] = list(word)
    check(
        count == c["words"] == 992
        and c["unreachable"] == 0
        and all(None not in row for row in goals)
        and c["goals"] == goals,
        "shortest paths",
    )
    for q, w in zip([1, 16, 64, 256], c["workloads"], strict=True):
        cache = {i: goals[i] for i in range(min(q, 8))}
        check(
            (q, len(cache), len(encode(cache))) == (w["q"], w["sources"], w["cache_bytes"]), "cache"
        )


def replay(trace, pool, truth, anchors):
    for step in trace["steps"]:
        varying = [(a, x) for a, x in product((0, 1), X) if len({p[a][x] for p in pool}) > 1]
        check(bool(varying), "redundant query")
        a, x = min(varying)
        y = truth[a][x]
        pool = [p for p in pool if p[a][x] == y]
        check(
            step
            == {"action": a, "x": x, "label": y, "reading": anchors[y], "remaining": len(pool)},
            "repeat",
        )
    check(pool == [truth] and trace["calls"] == 16 + len(trace["steps"]), "stop")
    return trace["calls"]


def audit_panel(p, g, phase, rev):
    check((p["gauge"], p["phase"], p["reverse"]) == (g, phase, rev), "design")
    a = [g.index((x & 4) | ((x + 1) % 4)) for x in g]
    c = [g.index(x ^ 4) for x in g]
    b = [g.index(((x ^ 4) & 4) | ((phase - x) % 4)) for x in g]
    slots = [[a, c], [a, b]][:: (-1 if rev else 1)]
    check(p["slots"] == slots, "truth")
    anchors = [obs(t, t) for t in g]
    log = [obs(g[x], g[y]) for u, v in zip(*slots, strict=True) for x, y in zip(u, v, strict=True)]
    check(sha256(encode([anchors, log])).hexdigest() == p["evidence_sha256"], "evidence")

    # A is forced. For B the discordant label pairs form a matching.
    # Enumerate all 8! B permutations. Each feasible choice on a matched
    # pair extends by exchanging both corresponding column pairs.
    pairs = [tuple(sorted({i, j})) for i, j in zip(c, b, strict=True)]
    edges = sorted({e for e in pairs if len(e) == 2})
    check(
        all(pairs.count(e) == 2 for e in edges)
        and len(set(sum(edges, ()))) == 2 * len(edges)
        and [list(e) for e in edges] == p["components"],
        "matching",
    )
    pool = [[a, list(row)] for row in permutations(X) if all(row[i] in pairs[i] for i in X)]
    check(len(pool) == 2 ** len(edges) and p["candidates"] == pool, "complete scratch set")
    check(
        p["library"] == [t for t in pool if compose(a, t[1]) == compose(t[1], a)] == [[a, c]],
        "library",
    )
    calls = []
    for index, (r, truth) in enumerate(zip(p["records"], slots, strict=True)):
        v = truth[1]
        law = "commuting" if v == c else "inverting"
        check(
            r["swapped"] == bool(index)
            and r["law"] == law
            and r["ab"] == compose(a, v)
            and r["ba"] == compose(v, a),
            "law",
        )
        check(
            r["library_status"] == ("correct" if v == c else "wrong")
            and r["stale_correct"] == (index == 0)
            and r["stale_hits"] == [8, sum(v[i] == slots[0][1][i] for i in X)],
            "guesses",
        )
        calls.append(
            [
                replay(r["traces"][arm], pool if arm == "scratch" else slots, truth, anchors)
                for arm in ARMS
            ]
        )
        check(calls[-1] == [17, 17, 16 + len(edges)], "repeat count")
        certify(r, truth)
    if rev:
        changed = [i for i in X if b[i] != c[i]]
        check(p["edits"] == [{"swapped": s, "changed_b": changed} for s in (False, True)], "edit")
    return calls


def main():
    raw = (HERE / "reader.json").read_bytes()
    check(sha256(raw).hexdigest() == DIGEST, "receipt hash")
    d = json.loads(raw)
    check(
        len(raw) == d["artifact_bytes"]
        and d["study"] == "as3-reader"
        and d["mode"] == "open"
        and d["complete"]
        and d["outcome"] == "DIAGNOSTIC",
        "receipt",
    )
    check(
        d["prefix_counts"] == {"0": 40320**2, "4": 24 * 40320}
        and (d["source_resets"], d["target_resets"], d["passive_transition_calls"]) == (16, 8, 16),
        "inputs",
    )
    audit_source(d)
    calls = []
    for p, args in zip(d["panels"], product(LAYOUTS, range(4), (False, True)), strict=True):
        calls.extend(audit_panel(p, *args))
    check(
        d["checks"] == {"worlds": 48, "stable_guesses": 24, "library_wrong": 24, "words": 47616},
        "counts",
    )
    records = [r for p in d["panels"] for r in p["records"]]
    edits = [e for p in d["panels"] for e in p.get("edits", [])]
    check(
        len({p["evidence_sha256"] for p in d["panels"]}) == 24
        and len({r["certificate"]["direct_hex"] for r in records}) == 15,
        "distinct inputs and exports",
    )
    check(len(edits) == 24 and sum(len(e["changed_b"]) for e in edits) == 144, "changed entries")
    check(
        sum(r["stale_correct"] for r in records) == 24
        and sum(r["library_status"] == "wrong" for r in records) == 24,
        "conditional counts",
    )
    for arm, col in zip(ARMS, zip(*calls, strict=True), strict=True):
        source = 0 if arm == "scratch" else 16
        caps = {str(k): sum(x <= k for x in col) for k in (0, 4, 16, 17, 18, 19, 20, 64)}
        check(
            d["summary"][arm]
            == {
                "total": sum(col),
                "source_resets": source,
                "target_resets": 8 * len(col),
                "solved": caps,
            },
            "cost",
        )
        print(arm, "transitions", sum(col), "unit cost", sum(col) + 8 * len(col) + source)
    print("Verified 48 worlds, 47,616 word/start pairs and 3,072 shortest paths.")


if __name__ == "__main__":
    main()
