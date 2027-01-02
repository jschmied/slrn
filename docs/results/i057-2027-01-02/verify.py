"""Independent I-057 audit. Run with Python 3.12 from any directory."""

import gzip
import json
import operator
from functools import cache, reduce
from hashlib import sha256
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = "d63a06a8de71b0fa9bb0897e96c271b6ac9ef7a213c7161d5581be8dae90e714"
LAYOUTS = [[3, 6, 0, 4, 2, 7, 5, 1], [4, 1, 7, 3, 2, 6, 0, 5], [2, 0, 6, 5, 7, 1, 3, 4]]
X = range(8)
ARMS = ("cold", "pooled", "linear", "contrast", "unrestricted")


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


FULL = (1 << 256) - 1
SPARSE = sum(1 << m for m in range(256) if m.bit_count() <= 2)
ONE = [sum(1 << m for m in range(256) if m & (1 << i)) for i in X]


def source(d):
    samples = [[obs(i, i), obs(i, (i + 1) % 8)] for i in X]
    check(sha256(encode(samples)).hexdigest() == d["source_sha256"], "source")
    cols, k, weights = d["source"]["model"]
    check(len(cols) == len(set(cols)) == 15 and k > 0, "fit")
    for i in X:
        centered = [8 * H[i + 8][j] - sum(H[t + 8][j] for t in X) for j in range(16)]
        check(d["source"]["centered"][i] == centered, "contrast")
        for j, u, v in product(X, (0, 1), (0, 1)):
            if i == j:
                continue
            z = [a + b for a, b in zip(H[i + 8 * u], H[j + 8 * v], strict=True)]
            score = sum(z[c] * w for c, w in zip(cols, weights[i], strict=True))
            check(2 * score != k and (2 * score < k) == bool(u), "linear")
            check(
                (sum(a * b for a, b in zip(z, centered, strict=True)) > 0) == bool(u), "difference"
            )


def generate(g, phase, reverse, channel, mask):
    a = [g.index((x & 4) | ((x + 1) % 4)) for x in g]
    c = [g.index(x ^ 4) for x in g]
    b = [g.index(((x ^ 4) & 4) | ((phase - x) % 4)) for x in g]
    left, right = (b, c) if reverse else (c, b)
    anchors = [obs(t, t) for t in g]

    def column(x, slot):
        return H[g[x] + 8 * (slot ^ int(bool(mask & (1 << g[x]))))]

    log = [anchors[x] for x in a]
    for x, y in zip(left, right, strict=True):
        log.append([u + v for u, v in zip(column(x, 0), column(y, 1), strict=True)])
    return anchors, log, [a, (left, right)[channel]]


def alternatives(anchors, log, refs):
    # Recover physical labels by projecting the raw vectors on the Walsh basis.
    # Enumerate assignments to readings, then intersect the mask sets they imply.
    labels = {tuple(obs(i, i)): i for i in X}
    rank = {labels[tuple(a)]: i for i, a in enumerate(sorted(anchors))}
    name = {labels[tuple(a)]: i for i, a in enumerate(anchors)}
    options = []
    for z in log:
        cols = [i for i, h in enumerate(H) if sum(a * b for a, b in zip(h, z, strict=True)) == 16]
        check(len(cols) == 2, "sensor")
        i, j = cols
        if i % 8 == j % 8:
            options.append([(name[i % 8], FULL, FULL)])
            continue
        choices = []
        for t in (i, j):
            refs.setdefault(t % 8, t // 8)
        for t, u in ((i, j), (j, i)):
            physical = local = FULL
            for site, slot in ((t, 0), (u, 1)):
                needed = slot ^ (site // 8)
                one = ONE[rank[site % 8]]
                physical &= one if needed else FULL ^ one
                local &= one if needed ^ refs[site % 8] else FULL ^ one
            choices.append((name[t % 8], physical, local))
        options.append(choices)
    out = {}
    for choice in product(*options):
        row = tuple(t[0] for t in choice)
        if len(set(row[8:])) != 8:
            continue
        # The observed discordant pairs are a matching, each occurring twice.
        # Distinct destinations also make the complementary B a permutation.
        physical = local = FULL
        for _, p, q in choice:
            physical &= p
            local &= q
        if physical:
            out[row] = (physical | reverse_bits(physical), local | reverse_bits(local))
    return out


@cache
def reverse_bits(mask_set):
    # A global channel exchange takes each mask m to 255-m.
    return int(f"{mask_set:0256b}"[::-1], 2)


@cache
def plan(pool):
    if len(pool) == 1:
        return 0, 0, None
    costs = []
    for i in range(8, 16):
        lo = min(row[i] for row in pool)
        left = frozenset(row for row in pool if row[i] == lo)
        if left == pool:
            continue
        right = pool - left
        l, t, _ = plan(left)
        r, u, _ = plan(right)
        costs.append((1 + max(l, r), len(pool) + t + u, i))
    return min(costs)


def replay(t, tables, truth, prior, local, refs):
    support = {row: m[local] & prior for row, m in tables.items() if m[local] & prior}
    check(t["refs"] == refs and t["before"] == prior.bit_count(), "prior")
    check(t["pool"] == [list(row) for row in sorted(support)], "pool")
    pool = frozenset(support)
    check(truth in pool and len(pool) >= 2, "passive")
    for step in t["steps"]:
        depth, total, i = plan(pool)
        check(i is not None, "extra query")
        pool = frozenset(row for row in pool if row[i] == truth[i])
        check(
            step
            == {
                "index": i,
                "label": truth[i],
                "remaining": len(pool),
                "depth": depth,
                "total": total,
            },
            "policy",
        )
    check(
        pool == {truth} and t["answer"] == list(truth) and t["calls"] == 16 + len(t["steps"]),
        "stop",
    )
    post = support[truth]
    check(t["masks"] == hex(post) and t["after"] == post.bit_count(), "posterior")
    return post


def stale(tables, truth):
    pool = [row for row, m in tables.items() if m[0] & 1]
    if not pool:
        return {"status": "refused", "repeats": 0}
    x, y = pool
    i = next(i for i in X if x[i + 8] != y[i + 8]) + 8
    (pick,) = [r for r in pool if r[i] == truth[i]]
    return {
        "status": "correct" if pick == truth else "wrong",
        "repeats": 1,
        "index": i,
        "label": truth[i],
        "answer": list(pick),
    }


def stream(p, group, mask, order):
    prior = FULL if group == "dense" else SPARSE
    check(
        (p["group"], p["mask"], p["order"], p["prior"]) == (group, mask, order, prior.bit_count()),
        "stream",
    )
    memory = {a: prior if a in ("linear", "contrast") else FULL for a in ARMS}
    refs = {}
    for n, r in enumerate(p["records"]):
        rev = n >= 8
        channel = n // 4 % 2
        phase = (n % 4) ^ order
        g = LAYOUTS[((n // 4) * 4 + phase) % 3]
        check(
            (r["reverse"], r["channel"], r["phase"], r["gauge"]) == (rev, channel, phase, g),
            "schedule",
        )
        anchors, log, truth = generate(g, phase, rev, channel, mask)
        check(sha256(encode([anchors, log])).hexdigest() == r["evidence_sha256"], "evidence")
        check(r["law"] == ("inverting" if rev ^ channel else "commuting"), "law")
        certify(r, truth)
        answer = tuple(reduce(operator.iadd, truth, []))
        cold_refs = {}
        cold = alternatives(anchors, log, cold_refs)
        pooled = alternatives(anchors, log, refs)
        for arm in ARMS:
            local = arm in ("cold", "pooled")
            fresh = arm == "cold"
            count = len(cold_refs if fresh else refs) if local else 0
            memory[arm] = replay(
                r["traces"][arm],
                cold if fresh else pooled,
                answer,
                FULL if fresh else memory[arm],
                local,
                count,
            )
        check(r["stale"] == stale(pooled, answer), "stale")
    check(len(p["records"]) == 16, "stream length")


def totals(panels):
    rows = [r for p in panels for r in p["records"]]
    result = {}
    for arm in ARMS:
        repeats = [len(r["traces"][arm]["steps"]) for r in rows]
        sources = 0 if arm in ("cold", "pooled") else len(panels) * 16
        result[arm] = {
            "transitions": 16 * len(rows) + sum(repeats),
            "repeats": sum(repeats),
            "target_resets": 8 * len(rows),
            "source_resets": sources,
            "unit_cost": 24 * len(rows) + sum(repeats) + sources,
            "solved": {
                str(k): sum(x + 16 <= k for x in repeats) for k in (0, 4, 16, 17, 18, 19, 20, 64)
            },
            "by_episode": [sum(repeats[i::16]) for i in range(16)],
        }
    result["stale"] = {
        key: sum(r["stale"]["status"] == key for r in rows)
        for key in ("correct", "refused", "wrong")
    }
    return result


def main():
    raw = gzip.decompress((HERE / "shift.json.gz").read_bytes())
    check(sha256(raw).hexdigest() == DIGEST, "receipt hash")
    d = json.loads(raw)
    check(
        len(raw) == d["artifact_bytes"]
        and d["study"] == "as3-shift"
        and d["mode"] == "open"
        and d["complete"]
        and d["outcome"] == "DIAGNOSTIC",
        "receipt",
    )
    check(
        (
            d["source_resets_per_stream"],
            d["target_resets_per_episode"],
            d["passive_transition_calls"],
        )
        == (16, 8, 16),
        "prices",
    )
    source(d)
    design = {
        "stable": [0],
        "one": [2**i for i in X],
        "two": [m for m in range(256) if m.bit_count() == 2],
        "dense": [51, 90, 240],
    }
    panels = d["panels"]
    offset = 0
    summary = {}
    for group, masks in design.items():
        for order in range(2):
            subset = panels[offset : offset + len(masks)]
            for p, m in zip(subset, masks, strict=True):
                stream(p, group, m, order)
            summary[f"{group}_{order}"] = totals(subset)
            offset += len(subset)
    check(len(panels) == offset == 80 and summary == d["summary"], "summary")
    records = [r for p in panels for r in p["records"]]
    check(
        len({r["evidence_sha256"] for r in records}) == 396
        and len({r["certificate"]["direct_hex"] for r in records}) == 11,
        "distinct",
    )
    overall = totals(panels)
    check(
        d["checks"]
        == {
            "streams": 80,
            "worlds": len(records),
            "words": 992 * len(records),
            "stale_errors": overall["stale"]["wrong"],
        },
        "counts",
    )
    for a in ARMS:
        print(a, overall[a]["transitions"], overall[a]["unit_cost"])
    print("stale", overall["stale"])
    print("Verified", len(records), "episodes and", len(records) * len(ARMS), "traces")


if __name__ == "__main__":
    main()
