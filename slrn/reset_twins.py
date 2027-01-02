"""Finite public AS-2 problems and the solver's table-based posterior. No world IDs as inputs."""

from itertools import combinations, product

FAMILIES = ("direct", "exchange", "hidden", "conflict", "contingent", "partial")
BITS = tuple(product(range(2), repeat=2))
CAP = 4


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def problem(family, swap=False, reverse=False):
    check(family in FAMILIES, "family")
    multi = family in ("contingent", "partial")
    actions = ("ABC" if multi else "U") + "VW"
    worlds = BITS if multi else ((0, 0), (1, 0))
    if reverse:
        actions = actions[::-1]
        worlds = worlds[::-1]

    def state(b, h):
        return 2 * h + b if swap else 2 * b + h

    def test(word, hidden=False, start=(0, 0)):
        return (state(*start), tuple(actions.index(a) for a in word), int(swap ^ hidden))

    tables = []
    for i, j in worlds:
        toggle = {"U": i, "A": i, "B": (1 - i) * j, "C": i * j}
        table = []
        for a in actions:
            row = []
            for s in BITS:
                b, h = s[::-1] if swap else s
                if a == "V":
                    row.append(state(1 - b, h))
                elif a == "W":
                    row.append(state(h, b))
                else:
                    row.append(state(b, h ^ toggle[a]))
            table.append(tuple(row))
        tables.append(tuple(table))

    passive = [
        (test(w), int("V" in w))
        for w in (("", "A", "B", "C", "V") if multi else ("", "U", "V", "UV"))
    ]
    if family == "conflict":
        passive.append((test("V"), 0))
    probes = [
        test("V"),
        test("", start=(1, 0)),
        test("A" if multi else "U", start=(0, 1)),
        test("", start=(0, 1)),
    ]
    if family in ("direct", "conflict"):
        probes.append(test("U", True))
    if family != "hidden":
        for a in "ABC" if family == "contingent" else ("A" if multi else "U"):
            probes.append(test(a + "W"))
        probes.append(test("W"))
    if reverse:
        probes.reverse()
    queries = {"visible": ("bit", (test("V"),))}
    if multi:
        vector = tuple(test(w, True) for w in "ABC")
        queries.update(vector=("tuple", vector), i=("bit", vector[:1]), j=("or", vector[1:]))
    else:
        queries["theta"] = ("bit", (test("U", True),))
    return {
        "tables": tuple(tables),
        "menu": tuple(probes),
        "passive": tuple(passive),
        "queries": queries,
        "ordinary": int(swap),
        "prior": "uniform",
        "cap": CAP,
        "cost": "one reset and one read per paid word",
    }


def observe(table, test):
    state, word, sensor = test
    for action in word:
        state = table[action][state]
    return BITS[state][sensor]


def answers(table, queries):
    out = {"rule": table}
    for key, (op, tests) in queries.items():
        values = tuple(observe(table, t) for t in tests)
        out[key] = values if op == "tuple" else max(values) if op == "or" else values[0]
    return out


class Solver:
    """All solver data are computed from the public input and the submitted log."""

    def __init__(self, public):
        self.public = public
        self.ids = tuple(range(len(public["tables"])))
        self.probes = tuple(range(len(public["menu"])))
        self.values = [answers(t, public["queries"]) for t in public["tables"]]
        self.predict = tuple(tuple(observe(t, q) for q in public["menu"]) for t in public["tables"])
        self.separators = {
            (a, b): tuple(p for p in self.probes if self.predict[a][p] != self.predict[b][p])
            for a, b in combinations(self.ids, 2)
        }
        self.root = self.filter(public["passive"])
        self.objective = None
        for key in ("rule", "i"):
            if not self.root or key not in self.values[0]:
                continue
            if all(
                self.separators[a, b] or self.values[a][key] == self.values[b][key]
                for a, b in combinations(self.root, 2)
            ):
                self.objective = key
                break

    def filter(self, records):
        return tuple(
            i
            for i, t in enumerate(self.public["tables"])
            if all(observe(t, q) == y for q, y in records)
        )

    def split(self, ids, p):
        return tuple(tuple(i for i in ids if self.predict[i][p] == y) for y in (0, 1))

    def done(self, ids):
        return self.objective is None or len({self.values[i][self.objective] for i in ids}) <= 1

    def submit(self, ids, records):
        if not ids:
            # A subset containing a contradiction suffices. Shrink to a duplicate if present.
            subset = next(
                (
                    (a, b)
                    for a, b in combinations(range(len(records)), 2)
                    if records[a][0] == records[b][0] and records[a][1] != records[b][1]
                ),
                tuple(range(len(records))),
            )
            return {"ids": (), "status": "INCONSISTENT", "conflict": subset}
        queries = {}
        for key in self.values[0]:
            groups = {}
            for i in ids:
                groups.setdefault(self.values[i][key], []).append(i)
            classes = [tuple(g) for g in groups.values()]
            # Class probability is the exact ratio of class size to survivor count.
            probs = [(len(g), len(ids)) for g in classes]
            item = queries[key] = {"classes": classes, "posterior": probs}
            if len(groups) == 1:
                item.update(status="CERTIFIED", answer=next(iter(groups)))
                continue
            pairs = [
                (a, b)
                for a, b in combinations(ids, 2)
                if self.values[a][key] != self.values[b][key]
            ]
            pair = min(pairs, key=lambda ab: bool(self.separators[ab]))
            tests = self.separators[pair]
            item.update(status="AMBIGUOUS", witness=pair, permanent=not tests)
            if tests:
                item["separator"] = tests[0]
            else:
                item["responses"] = self.predict[pair[0]]
        return {"ids": ids, "status": "CONSISTENT", "queries": queries}
