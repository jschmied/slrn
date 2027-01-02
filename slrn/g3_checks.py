"""Independent exact-one SAT, enumerated tiny products and planted falsifiers."""

from itertools import product

from .frozen_study import check
from .g3_world import (
    TINY,
    Packet,
    overlap,
    proof,
    public,
    residual,
    response,
    support,
    verify,
    walk,
)


class SearchLimit(Exception):
    pass


class ExactOne:
    """Incremental SAT for the row and column clauses, with negative nogoods.

    A bit is an allowed edge. Each group is one positive clause with
    pairwise mutexes. Unit propagation removes other literals of each
    satisfied group. A blocked completion is local to one query.
    """

    def __init__(self, graphs):
        m = self.m = len(graphs[0])
        self.n = len(graphs)
        self.bits = {}
        self.groups = []
        for a, g in enumerate(graphs):
            columns = [0] * m
            for x, row in enumerate(g):
                group = 0
                for y in row:
                    b = 1 << len(self.bits)
                    self.bits[a, x, y] = b
                    group |= b
                    columns[y] |= b
                self.groups.append(group)
            self.groups.extend(columns)
        self.mask = (1 << len(self.bits)) - 1
        self.nogoods = set()
        self.nodes = 0
        self.limit = None
        self.prefer = 0

    def unit(self, a, x, y, yes):
        b = self.bits[a, x, y]
        if yes:
            self.mask &= ~(self.groups[2 * self.m * a + x] ^ b)
        else:
            self.mask &= ~b

    def propagate(self, allowed, block):
        while True:
            before = allowed
            chosen = 0
            branch = 0
            for group in self.groups:
                present = group & allowed
                if not present:
                    return 0, 0
                if present.bit_count() == 1:
                    chosen |= present
                elif not branch or present.bit_count() < branch.bit_count():
                    branch = present
            for group in self.groups:
                used = chosen & group
                if used:
                    if used.bit_count() > 1:
                        return 0, 0
                    allowed &= ~(group ^ used)
            for forbidden in (*self.nogoods, block):
                if not forbidden or forbidden & allowed != forbidden:
                    continue
                rem = forbidden & ~chosen
                if not rem:
                    return 0, 0
                if rem.bit_count() == 1:
                    allowed &= ~rem
            if allowed == before:
                return allowed, branch

    def search(self, mask, block=0, path=0):
        self.nodes += 1
        if self.limit and self.nodes > self.limit:
            raise SearchLimit
        mask, options = self.propagate(mask, block)
        if not mask and not block and path and len(self.nogoods) < 64:
            self.nogoods.add(path)
        if not options:
            return mask
        while options:
            order = options & self.prefer or options
            edge = order & -order
            found = self.search(mask & ~options_for(edge, self.groups), block, path | edge)
            if found:
                return found
            options ^= edge
        return 0

    def decode(self, model):
        ans = [[-1] * self.m for _ in range(self.n)]
        for (a, x, y), b in self.bits.items():
            if model & b:
                ans[a][x] = y
        return ans

    def query(self, p, q, yes):
        # Exclude every concrete path contradicting the observed endpoint.
        if len(q) == 4:
            self.unit(q[2] - 1, p.r[q[0]], q[-1], yes)
            return

        def extend(s, word, mask):
            if not word:
                if (s == q[-1]) != yes:
                    self.nogoods.add(mask)
                return
            a = word[0] - 1
            x = p.r[s]
            for y in p.rows[a][x]:
                extend(y, word[1:], mask | self.bits[a, x, y])

        extend(q[0], q[2:-1:2], 0)


def options_for(edge, groups):
    return next(group for group in groups if edge & group) ^ edge


def tiny():
    cells = [(x, y) for x in range(4) for y in range(4)]
    menu = [(x, 0, a, y) for a in (1, 2) for x, y in cells]
    menu.extend((x, 0, a, 0, b, y) for a, b in product((1, 2), repeat=2) for x, y in cells)
    return public(list(range(4)), [cells, cells], menu)


def domain_models(p, log):
    # Independent exhaustive domain solver for diagnostic packets.
    rows = residual(p, log)
    opts = [[t for t in TINY if all(y in dom[x] for x, y in enumerate(t))] for dom in rows]
    return {t for t in product(*opts) if all(walk(p, t, p.menu[i]) == v for i, v in log)}


def sat_models(p, log):
    engine = ExactOne(p.rows)
    for i, v in log:
        engine.query(p, p.menu[i], v)
    found = set()
    while model := engine.search(engine.mask):
        table = tuple(map(tuple, engine.decode(model)))
        check(table not in found, "SAT duplicate")
        found.add(table)
        engine.nogoods.add(model)
    return found


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError("planted invalid input accepted")


def exhaust():
    p = Packet(tiny())
    tables = list(product(TINY, repeat=2))
    universe = (1 << len(tables)) - 1
    masks = [sum(1 << j for j, t in enumerate(tables) if response(p, t, q)) for q in p.menu]
    checked = 0
    for j, t in enumerate(tables):
        other = ((t[0][1], t[0][0], *t[0][2:]), t[1])
        direct = p.index[(0, 0, 1, t[0][0])]
        mixed = p.index[(0, 0, 1, 0, 2, t[1][t[0][0]])]
        log = []
        for idx, q in enumerate(p.menu):
            v = walk(p, t, q)
            check(v == bool(masks[idx] & (1 << j)), "composition disagreement")
            if walk(p, other, q) == v:
                log.append([idx, v])
        check(proof(p, t, log) is None, "missed cycle")
        for extra, expected in (
            ([], {t, other}),
            ([[direct, True]], {t}),
            ([[mixed, True]], {t}),
            ([[direct, True], [direct, False]], set()),
        ):
            packet = log + extra
            allowed = universe
            for i, v in packet:
                allowed &= masks[i] if v else ~masks[i]
            exact = {u for h, u in enumerate(tables) if allowed >> h & 1}
            check(
                exact == expected == domain_models(p, packet) == sat_models(p, packet),
                "tiny decision",
            )
            checked += 1
        positive = log + [[direct, True]]
        order = proof(p, t, positive)
        verify(p, t, positive, order)
        reject(verify, p, other, positive, order)
        reject(verify, p, t, log, order)
        reject(verify, p, t, positive, [[0] * 4, order[1]])
    import json

    for k, i, j in (("menu", 0, 0), ("menu", 0, 2), ("edges", 0, 0)):
        raw = json.loads(tiny())
        raw[k][i][j] = [7, 0] if k == "edges" else 7
        reject(Packet, public(**raw))
    return {
        "products": len(tables),
        "queries_per_table": len(p.menu),
        "decisions": checked,
        "bad_proofs": 3 * len(tables),
        "invalid": 3,
    }


def separation():
    out = []
    for m in (8, 16, 32):
        values = [overlap(support(m, f)) for f in range(3)]
        check(values == [4, 3, 2], "family collision")
        out.append(values)
    return out
