"""Independent Boolean substitution checker for AS-2. No table simulator or solver imports."""

from itertools import combinations


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Checker:
    def __init__(self, public, family, swap, reverse):
        self.public = public
        self.multi = family in ("contingent", "partial")
        self.n = 4 if self.multi else 2
        self.ids = tuple(range(self.n))
        self.reverse = reverse
        self.b = int(swap)
        self.alphabet = "ABCVW" if self.multi else "UVW"
        require(len(public["tables"]) == self.n and public["ordinary"] == self.b, "prior")
        self.validate_menu(family)
        self.values = []
        for i in self.ids:
            # Evaluate all one-letter state equations, including unobserved inputs.
            table = tuple(
                tuple(2 * self.bit(i, (s, (a,), 0)) + self.bit(i, (s, (a,), 1)) for s in range(4))
                for a in range(len(self.alphabet))
            )
            require(public["tables"][i] == table, "action table")
            u, v = self.assignment(i)
            answer = {"rule": table, "visible": 1}
            if self.multi:
                answer.update(i=u, j=v, vector=(u, 0 if u else v, v if u else 0))
            else:
                answer.update(theta=u)
            self.values.append(answer)
        self.menu = tuple(tuple(self.bit(i, q) for q in public["menu"]) for i in self.ids)
        self.separators = {
            (a, b): tuple(
                p for p, (x, y) in enumerate(zip(self.menu[a], self.menu[b], strict=True)) if x != y
            )
            for a, b in combinations(self.ids, 2)
        }
        self.pairs = tuple(
            (a, b)
            for a, b in combinations(self.ids, 2)
            if self.assignment(a)[0] == self.assignment(b)[0] or not self.multi
        )

    def assignment(self, i):
        k = self.n - 1 - i if self.reverse else i
        return divmod(k, 2) if self.multi else (k, 0)

    def bit(self, i, test):
        start, word, channel = test
        u, v = self.assignment(i)
        # Work backwards from the queried coordinate. W swaps the source coordinate.
        parity = 0
        for a in reversed(word):
            op = self.alphabet[-1 - a if self.reverse else a]
            if op == "W":
                channel = 1 - channel
            elif channel == self.b:
                parity ^= int(op == "V")
            elif op in ("A", "U"):
                parity ^= u
            elif (op == "B" and not u) or (op == "C" and u):
                parity ^= v
        return parity ^ ((start >> (1 - channel)) & 1)

    def validate_menu(self, family):
        def decode(t):
            s, w, c = t
            alphabet = self.alphabet[::-1] if self.reverse else self.alphabet
            require(
                0 <= s < 4 and c in (0, 1) and all(0 <= a < len(alphabet) for a in w), "test domain"
            )
            return (
                s if not self.b else (0, 2, 1, 3)[s],
                "".join(alphabet[a] for a in w),
                c ^ self.b,
            )

        extras = {
            "direct": ["U", "UW", "W"],
            "conflict": ["U", "UW", "W"],
            "exchange": ["UW", "W"],
            "hidden": [],
            "contingent": ["AW", "BW", "CW", "W"],
            "partial": ["AW", "W"],
        }
        expected = [(0, "V", 0), (2, "", 0), (1, self.alphabet[0], 0), (1, "", 0)]
        expected.extend((0, w, int(w == "U")) for w in extras[family])
        if self.reverse:
            expected.reverse()
        require(list(map(decode, self.public["menu"])) == expected, "legal probes")
        passive = (
            [("", 0), ("A", 0), ("B", 0), ("C", 0), ("V", 1)]
            if self.multi
            else [("", 0), ("U", 0), ("V", 1), ("UV", 1)]
        )
        if family == "conflict":
            passive.append(("V", 0))
        require(
            [(decode(q), y) for q, y in self.public["passive"]]
            == [((0, w, 0), y) for w, y in passive],
            "passive",
        )
        expected_queries = {"visible": ("bit", [(0, "V", 0)])}
        if self.multi:
            words = [(0, w, 1) for w in "ABC"]
            expected_queries.update(
                vector=("tuple", words), i=("bit", words[:1]), j=("or", words[1:])
            )
        else:
            expected_queries["theta"] = ("bit", [(0, "U", 1)])
        require(
            {k: (op, list(map(decode, tests))) for k, (op, tests) in self.public["queries"].items()}
            == expected_queries,
            "query definition",
        )

    def survivors(self, records):
        return tuple(i for i in self.ids if all(self.bit(i, q) == y for q, y in records))

    def verify(self, submission, records):
        ids = self.survivors(records)
        require(submission["ids"] == ids, "survivors")
        if not ids:
            require(
                submission["status"] == "INCONSISTENT" and "queries" not in submission,
                "conflict precedence",
            )
            subset = submission["conflict"]
            require(
                subset
                and all(0 <= j < len(records) for j in subset)
                and not self.survivors([records[j] for j in subset]),
                "conflict subset",
            )
            return
        require(
            submission["status"] == "CONSISTENT"
            and set(submission["queries"]) == set(self.values[0]),
            "queries",
        )
        for key, item in submission["queries"].items():
            values = [a[key] for a in self.values]
            classes = {tuple(b for b in ids if values[a] == values[b]) for a in ids}
            require(
                len(classes) == len(item["classes"]) and set(item["classes"]) == classes,
                "query classes",
            )
            require(
                item["posterior"] == [(len(g), len(ids)) for g in item["classes"]], "class masses"
            )
            if len(classes) == 1:
                require(
                    item["status"] == "CERTIFIED" and item["answer"] == values[ids[0]],
                    "submitted answer",
                )
                continue
            require(item["status"] == "AMBIGUOUS" and "answer" not in item, "false commitment")
            a, b = item["witness"]
            require(a in ids and b in ids and a < b and values[a] != values[b], "ambiguity witness")
            permanent = any(
                values[i] != values[j] and self.menu[i] == self.menu[j]
                for i, j in combinations(ids, 2)
            )
            require(permanent == item["permanent"], "permanence")
            if permanent:
                require(self.menu[a] == self.menu[b] == item["responses"], "permanent witness")
            else:
                require(item["separator"] in self.separators[a, b], "separator")
