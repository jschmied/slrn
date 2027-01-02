"""Independent C receipt replay using signed basis products and graph search."""

import gzip
import json
from collections import deque
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np

X = tuple(range(8))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def mul(a, b):
    # 1,i,j,k encoded by high bits, sign by low bit.
    i, j = a // 2, b // 2
    neg = i == j != 0 or (i, j) in ((2, 1), (3, 2), (1, 3))
    return a ^ b ^ int(neg)


def action(l, r):
    return tuple(mul(mul(l, x), r ^ int(r >= 2)) for x in X)


def change(row, g):
    return [g.index(row[x]) for x in g]


def decode(wire):
    raw = bytes.fromhex(wire)
    g = raw[4:12]
    check(
        len(raw) == 16 and raw[:4] == b"AG\x01\x04" and not g[0] and sorted(g) == list(X), "layout"
    )
    check(max(raw[12:]) < 8 and all(x % 2 == 0 for x in raw[13::2]), "factors")
    return [change(action(*raw[i : i + 2]), g) for i in [12, 14]]


def completions(r):
    def extend(v):
        return [v + list(z) for z in permutations(sorted(set(X) - set(v)))]

    pairs = [list(t) for t in product(*map(extend, r["observed"]))]
    check(r["count"] == len(pairs), "count")
    if r["status"] == "ambiguous":
        check(len(pairs) == 4 and r["witnesses"] == pairs[:2] and "wire" not in r, "ambiguity")
        return
    check(pairs == [r["direct"]], "direct")
    if r["status"] == "unsupported":
        moves = {action(i, j) for i, j in product(X, repeat=2)}
        check("wire" not in r, "unsupported")
        for g in permutations(X):
            if all(tuple(g[row[g.index(i)]] for i in X) in moves for row in r["direct"]):
                raise ValueError("representable")
        return
    check(r["status"] == "verified" and decode(r["wire"]) == r["direct"], "wire")
    return r["direct"]


def memory(rows):
    keys = np.eye(8, 12, dtype="<f4")[None]
    table = np.array(rows + [[x ^ n for x in X] for n in [1, 2, 4, 0]]).T
    v = np.zeros((1, 8, 8, 9), dtype="<f4")
    v[0, :, :, :8] = np.eye(8)[table]
    v[0, :, :, 8] = table & 1
    h = sha256()
    for data in (keys, v):
        h.update(str((data.shape, data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def search(pair, x):
    paths = [None] * 8
    paths[x] = []
    queue = deque([x])
    while queue:
        i = queue.popleft()
        for a, row in enumerate(pair):
            y = row[i]
            if paths[y] is None:
                paths[y] = paths[i] + [a]
                queue.append(y)
    return paths


def replay(primary, other, s):
    check(memory(primary + other) == s["memory"], "bank")
    goals = []
    answers = []
    for pair in [primary, other]:
        goals.append([search(pair, x) for x in X])
        for x in X:
            frontier = [x]
            for _ in range(8):
                answers.extend(frontier)
                frontier = [row[y] for y in frontier for row in pair]
    check(len(answers) == 4080 and sha256(bytes(answers)).hexdigest() == s["answers"], "answers")
    check(
        goals == s["goals"] and sum(r.count(None) for g in goals for r in g) == s["missing"] == 32,
        "paths",
    )
    return answers


def main():
    raw = gzip.decompress(Path(__file__).with_name("interface.json.gz").read_bytes())
    check(
        sha256(raw).hexdigest()
        == "45726456d6f29d4b63a8c51e3b700d1bc5948887d24de0c32207d6fc228b1fee",
        "digest",
    )
    d = json.loads(raw)
    check(d["complete"] and d["mode"] == "open" and len(d["panels"]) == 3, "matrix")
    check(
        d["checkpoint_sha256"] == "10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d"
        and d["frozen"] == "9a63bb9df03b6699fa3f8cfb87f6652815fe295b8064ed954f402847e975d113",
        "archive",
    )
    for p in d["panels"]:
        check(p["bank_bytes"] == 2688, "bytes")
        r = p["records"]
        check(
            r["twin"]["status"] == "ambiguous" and r["outside"]["status"] == "unsupported",
            "refusal",
        )
        g = p["gauge"]
        a = [(x & 4) | ((x + 1) % 4) for x in X]
        bs = {
            "commuting": [x ^ 4 for x in X],
            "dihedral": [(x ^ 4) & 4 | (-x) % 4 for x in X],
            "two_orbits": [(x & 4) | ((x - 1) % 4) for x in X],
            "outside": [4, 5, 7, 6, 0, 1, 3, 2],
            "twin": [4, 7, 6, 5, 2, 1, 0, 3],
        }
        for name, row in bs.items():
            n = 6 if name == "twin" else 7
            check(r[name]["observed"] == [change(x, g)[:n] for x in (a, row)], "observations")
        rules = {name: completions(record) for name, record in r.items()}
        old, new = rules["commuting"], rules["dihedral"]
        check(
            old[0] == new[0] and [[x, 1] for x in X if old[1][x] != new[1][x]] == p["changed"],
            "edit",
        )
        first, middle, last = [
            replay(pair, rules["two_orbits"], s)
            for pair, s in zip([old, new, old], p["stages"], strict=True)
        ]
        check(first == last and first[2040:] == middle[2040:], "preservation")
        check(
            sum(x != y for x, y in zip(first, middle, strict=True)) == p["changed_answers"] == 900,
            "changed",
        )
    print("3 layouts, 9 stages, 36720 answers, 1152 goals verified")


if __name__ == "__main__":
    main()
