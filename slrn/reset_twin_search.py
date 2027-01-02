"""Exact AS-2 policy search. All objectives use integer counts under the uniform prior."""

from itertools import combinations, permutations

from .reset_twins import CAP, check

POLICIES = ("passive", "random", "fixed", "eig", "ec2", "minimax")


class Search:
    def __init__(self, solver):
        self.s = solver
        self.trees = {}
        self.ceilings = {}
        self.fixed_nodes = 0
        self.greedy_nodes = 0
        self.fixed_orders = [self.fixed(k) for k in range(CAP + 1)]

    def splits(self, ids):
        for p in self.s.probes:
            parts = self.s.split(ids, p)
            if all(parts):
                yield p, parts

    def tree(self, ids):
        # Total paid calls across survivors is proportional to conditional mean.
        if ids not in self.trees:
            if self.s.done(ids):
                result = (0, 0, None)
            else:

                def cost(p, parts):
                    sub = [self.tree(child) for child in parts]
                    return (1 + max(x[0] for x in sub), len(ids) + sum(x[1] for x in sub), p)

                result = min(cost(p, parts) for p, parts in self.splits(ids))
            self.trees[ids] = result
        return self.trees[ids]

    def ceiling(self, ids, k):
        if (ids, k) not in self.ceilings:
            if self.s.objective is None:
                count = 0
            elif self.s.done(ids):
                count = len(ids)
            elif k == 0:
                count = 0
            else:
                count = max(
                    sum(self.ceiling(group, k - 1) for group in parts)
                    for _, parts in self.splits(ids)
                )
            self.ceilings[ids, k] = count
        return self.ceilings[ids, k]

    def fixed(self, k):
        if self.s.objective is None:
            return {"order": (), "solved": 0, "calls": 0}

        def score(order):
            self.fixed_nodes += 1
            groups = [self.s.root]
            calls = 0
            for p in order:
                calls += sum(map(len, groups))
                groups = [
                    g for ids in groups for g in self.s.split(ids, p) if g and not self.s.done(g)
                ]
            return sum(map(len, groups)), calls, order

        misses, calls, order = min(map(score, permutations(self.s.probes, k)))
        return {"order": order, "solved": len(self.s.root) - misses, "calls": calls}

    def edges(self, ids):
        key = self.s.objective
        return sum(self.s.values[i][key] != self.s.values[j][key] for i, j in combinations(ids, 2))

    def choices(self, policy, ids, used):
        check(policy in POLICIES, "unknown policy")
        if len(used) >= CAP or policy == "passive" or self.s.done(ids):
            return ()
        if policy == "random":
            return tuple(p for p in self.s.probes if p not in used)
        if policy == "fixed":
            return (self.fixed_orders[-1]["order"][len(used)],)
        if policy == "minimax":
            return (self.tree(ids)[2],)

        def score(p, parts):
            self.greedy_nodes += 1
            if policy == "eig":
                # Here every response is determined by the objective. Binary entropy
                # is strictly increasing with the smaller branch up to a tie.
                return (-min(map(len, parts)), p)
            # Minimize expected surviving cross-class weight, omitting common
            # denominator |ids| * |prior|**2. No posterior reweighting of edges.
            return (sum(len(g) * self.edges(g) for g in parts), p)

        return (min(score(p, parts) for p, parts in self.splits(ids))[1],)

    def describe(self):
        depth, calls, first = self.tree(self.s.root)
        caps = [self.ceiling(self.s.root, k) for k in range(CAP + 1)]
        return {
            "objective": self.s.objective,
            "adaptive": caps,
            "fixed": self.fixed_orders,
            "minimax": {"depth": depth, "calls": calls, "first": first},
            "nodes": {
                "fixed": self.fixed_nodes,
                "tree": len(self.trees),
                "ceiling": len(self.ceilings),
                "greedy": self.greedy_nodes,
            },
        }
