"""AS-2 E0. Exact finite interventions, query-level refusals and paired edits."""

import argparse
import hashlib
import json
import os
import resource
import signal
import sys
import time
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_twin_check, reset_twin_search, reset_twins
from .reset_twin_check import Checker
from .reset_twin_search import POLICIES, Search
from .reset_twins import CAP, FAMILIES, Solver, check

LIMIT = 600
MEMORY = 4 * 1024**3


def encode(value):
    def ratio(x):
        if isinstance(x, Fraction):
            return str(x)
        raise TypeError(type(x))

    return json.dumps(
        value, default=ratio, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rejected(verifier, submission, records):
    try:
        verifier.verify(submission, records)
    except ValueError:
        return
    raise ValueError("corruption accepted")


def audit(s, c):
    """Induction on all binary prefixes, including repeats and impossible outcomes."""
    check(
        s.separators == c.separators and s.values == c.values and s.predict == c.menu,
        "checker mismatch",
    )
    seen = set()
    bad = set()

    def visit(ids, records, left):
        check(ids == c.survivors(records), "prefix mismatch")
        if (ids, left) in seen:
            return
        seen.add((ids, left))
        cert = s.submit(ids, records)
        c.verify(cert, records)
        if ids and "survivor" not in bad:
            rejected(c, dict(cert, ids=ids + (c.n,)), records)
            bad.add("survivor")
        if ids:
            rule = cert["queries"]["rule"]
            if "separator" in rule and "separator" not in bad:
                wrong = deepcopy(cert)
                wrong["queries"]["rule"]["separator"] = next(
                    p for p in s.probes if len({r[p] for r in c.menu}) == 1
                )
                rejected(c, wrong, records)
                bad.add("separator")
            if "answer" in rule and "table" not in bad:
                wrong = deepcopy(cert)
                table = rule["answer"]
                wrong["queries"]["rule"]["answer"] = (((table[0][0] ^ 1,) + table[0][1:]),) + table[
                    1:
                ]
                rejected(c, wrong, records)
                bad.add("table")
        elif "conflict" not in bad:
            rejected(c, dict(cert, conflict=(0,)), records)
            bad.add("conflict")
        if left:
            for p, test in enumerate(s.public["menu"]):
                for y, child in enumerate(s.split(ids, p)):
                    visit(child, records + ((test, y),), left - 1)

    visit(s.root, s.public["passive"], CAP)
    check("conflict" in bad, "missing negative")
    return {
        "states": len(seen),
        "rejected": sorted(bad),
        "separation_sets": [
            {
                "pair": pair,
                "queries": [k for k in c.values[0] if c.values[pair[0]][k] != c.values[pair[1]][k]],
                "probes": ps,
                "first": ps[0] if ps else None,
            }
            for pair, ps in sorted(s.separators.items())
        ],
    }


def certified(cert, key):
    return (
        key is not None
        and cert["status"] == "CONSISTENT"
        and cert["queries"][key]["status"] == "CERTIFIED"
    )


def posterior_score(cert):
    # For each possible truth, compute Brier scores from the submitted class masses.
    result = {}
    for i in cert["ids"]:
        row = result[str(i)] = {}
        for key, item in cert["queries"].items():
            row[key] = sum(
                (Fraction(*prob) - int(i in group)) ** 2
                for group, prob in zip(item["classes"], item["posterior"], strict=True)
            )
    return result


class Evidence:
    def __init__(self, s, c):
        self.s, self.c = s, c
        self.entries = []
        self.index = {}
        self.passive = s.public["passive"]
        self.root = self.record(s.root, self.passive)
        self.edits = {}

    def record(self, ids, records):
        # Deduplicate equal posterior submissions. Inconsistent proofs cite log positions.
        key = ids if ids else records
        if key not in self.index:
            cert = self.s.submit(ids, records)
            self.c.verify(cert, records)
            self.index[key] = len(self.entries)
            self.entries.append(
                {
                    "submission": cert,
                    "brier": posterior_score(cert),
                    "survivor_count": len(ids),
                    "query_counts": {
                        k: len(q["classes"]) for k, q in cert.get("queries", {}).items()
                    },
                }
            )
        return self.index[key]

    def replay(self, records):
        ids = self.s.filter(records)
        ref = self.record(ids, records)
        self.c.verify(self.cert(ref), records)
        return ref

    def cert(self, ref):
        return self.entries[ref]["submission"]

    def branch(self, records, p):
        test = self.s.public["menu"][p]
        before = encode(records)
        children = []
        for y in (0, 1):
            edited = records + ((test, y),)
            children.append(self.replay(edited))
            check(encode(edited[:-1]) == before, "deletion changed prefix")
            check(self.replay(edited[:-1]) == self.replay(records), "deletion posterior")
        parent = self.replay(records)
        key = (parent, *children)
        if key not in self.edits:
            # Compare actual answers on each log. The frozen store always emits
            # its passive record, including after an intervention or deletion.
            def compare(left, right):
                changed = []
                preserved = []
                for name, item in self.cert(left)["queries"].items():
                    other = self.cert(right)["queries"][name]
                    if certified(self.cert(left), name) and certified(self.cert(right), name):
                        (preserved if item["answer"] == other["answer"] else changed).append(name)
                return {"changed": changed, "preserved": preserved}

            delta = compare(*children)
            frozen = compare(self.root, self.root)
            check("visible" in delta["preserved"] and not frozen["changed"], "edit controls")
            self.edits[key] = {
                "parent": parent,
                "by_bit": children,
                "deletion": parent,
                "posterior": delta,
                "frozen": frozen,
                "frozen_ref": self.root,
            }
        return parent, children

    def canonical(self, family):
        s, c = self.s, self.c
        outputs = []
        if family == "conflict":
            clean = self.passive[:-1]
            restored = self.replay(clean)
            check(
                self.cert(restored)["ids"] == s.ids and not self.cert(self.root)["ids"],
                "insert conflict",
            )
            check(
                encode(clean + (self.passive[-1],)) == encode(self.passive), "conflict restoration"
            )
            return [
                {
                    "remove_last": restored,
                    "append_again": self.root,
                    "restore": self.replay(self.passive[:-1]),
                }
            ]
        if family == "hidden":
            check(all(c.menu[a] == c.menu[b] for a, b in c.pairs), "hidden leak")
            return [{"permanent": self.root, "menu_responses": c.menu}]
        if family == "partial":
            check(all(c.menu[a] == c.menu[b] for a, b in c.pairs), "partial leak")

        pairs = c.pairs
        if family == "partial":
            pairs = [
                (a, b)
                for a, b in combinations(c.ids, 2)
                if c.assignment(a)[1] == c.assignment(b)[1]
            ]
        for a, b in pairs:
            i, _ = c.assignment(a)
            prefix = ()
            if family == "contingent":
                first = next(
                    p for p in s.probes if all(c.menu[w][p] == c.assignment(w)[0] for w in c.ids)
                )
                prefix = ((first, i),)
            records = self.passive + tuple((s.public["menu"][p], y) for p, y in prefix)
            probes = c.separators[tuple(sorted((a, b)))]
            check(len(probes) == (2 if family == "direct" else 1), "canonical splits")
            for p in probes:
                parent, children = self.branch(records, p)
                key = "i" if family == "partial" else "rule"
                check(not certified(self.cert(parent), key), "premature answer")
                for w in (a, b):
                    sub = self.cert(children[c.menu[w][p]])
                    check(
                        w in sub["ids"] and certified(sub, key) and certified(sub, "visible"),
                        "canonical edit",
                    )
                    if family == "partial":
                        check(
                            not certified(sub, "rule") and sub["queries"]["j"]["permanent"],
                            "partial refusal",
                        )
                if family == "contingent":
                    check(
                        certified(self.cert(parent), "i") and not certified(self.cert(parent), "j"),
                        "deleted j",
                    )
                change = self.edits[parent, *children]
                check(
                    key in change["posterior"]["changed"]
                    and key not in change["frozen"]["changed"],
                    "canonical flip",
                )
                check(not certified(self.cert(self.root), key), "frozen changed")
                outputs.append(
                    {
                        "pair": (a, b),
                        "prefix": prefix,
                        "before": parent,
                        "probe": p,
                        "by_bit": children,
                        "deletion": parent,
                        "frozen": self.root,
                        "frozen_flip": False,
                    }
                )
        return outputs


def decision_log(search, policy, evidence):
    """Emit the complete weighted policy tree. No checker chooses an action."""
    s = search.s
    nodes = []

    def visit(ids, used, records):
        choices = search.choices(policy, ids, used)
        ref = evidence.record(ids, records)
        node = [ref, []]
        index = len(nodes)
        nodes.append(node)
        for p in choices:
            check(p in s.probes and p not in used and len(used) < CAP, "illegal choice")
            branches = []
            for y, child in enumerate(s.split(ids, p)):
                if not child:
                    branches.append(None)
                    continue
                log = records + ((s.public["menu"][p], y),)
                branches.append(visit(child, used + (p,), log))
            node[1].append((p, *branches))
        return index

    visit(s.root, (), evidence.passive)
    return nodes


def score(nodes, evidence, reference=None, policy=None):
    """Walk both worlds together up to divergence. A split is charged once per shared path."""
    s, c = evidence.s, evidence.c
    objective = s.objective
    full = objective == "rule"
    totals = [Counter() for _ in range(CAP + 1)]
    world_calls = Counter()
    first = Counter()
    edits = []
    opportunities = useful = 0
    pairs = c.pairs
    verified = 0

    def walk(index, records, prob, steps, special, waste, first_use):
        nonlocal useful, opportunities, verified
        depth = len(records) - len(evidence.passive)
        ref, actions = nodes[index]
        sub = evidence.cert(ref)
        c.verify(sub, records)
        verified += 1
        ids = sub["ids"]
        if policy is not None:
            should_stop = (
                policy == "passive" or not objective or depth == CAP or certified(sub, objective)
            )
            check(bool(actions) != should_stop, "stop mismatch")
            if actions and policy == "random":
                unused = [
                    p
                    for p, t in enumerate(s.public["menu"])
                    if t not in [q for q, _ in records[len(evidence.passive) :]]
                ]
                check([p for p, _, _ in actions] == unused, "random support")
            else:
                check(len(actions) <= 1, "choice count")
        if not ids:
            check(not actions and not depth, "contradiction stop")
            return
        mass = prob * len(ids) / c.n
        solved = certified(sub, objective)
        rule = certified(sub, "rule")
        check(not actions or (not solved and depth < CAP), "late call")
        for cap in range(depth, depth + 1 if actions else CAP + 1):
            t = totals[cap]
            t["mass"] += mass
            t["rule"] += mass * rule
            t["visible"] += mass * certified(sub, "visible")
            if c.multi:
                for q in ("i", "j", "vector"):
                    t[q] += mass * certified(sub, q)
            t["calls"] += mass * depth
            t["resets"] += mass * depth
            t["reads"] += mass * depth
            t["transitions"] += mass * steps
            t["special_reads"] += mass * special
            t["wasted"] += mass * waste
            t["stopped"] += mass * int(not actions)
            if objective:
                t["solved"] += mass * solved
                t["matched_cost"] += mass * (depth if solved else cap + 1)
                if reference is not None:
                    t["within_one"] += (
                        prob * sum(solved and depth <= reference[i] + 1 for i in ids) / c.n
                    )
        if not actions:
            first[str(first_use) if first_use else "none"] += mass
            for i in ids:
                world_calls[i] += prob * depth
            return
        for p, zero, one in actions:
            weight = prob / len(actions)
            test = s.public["menu"][p]
            children = (zero, one)
            split = all(x is not None for x in children)
            # All legal outcome variation here is between objective classes.
            informative = any(
                c.values[a][objective] != c.values[b][objective] and p in c.separators[a, b]
                for a, b in combinations(ids, 2)
            )
            check(split == informative, "split mismatch")
            opportunities += mass / len(actions)
            useful += mass * informative / len(actions)
            if full and split:
                affected = [
                    (a, b) for a, b in pairs if a in ids and b in ids and p in c.separators[a, b]
                ]
                if affected:
                    parent, branches = evidence.branch(records, p)
                    check(
                        ref == parent and branches == [nodes[x][0] for x in children], "edit replay"
                    )
                    passed = all(certified(evidence.cert(r), "rule") for r in branches)
                    delta = evidence.edits[ref, *branches]["posterior"]
                    check(passed == ("rule" in delta["changed"]), "branch flip")
                    check(not rule and certified(sub, "visible"), "edit prefix")
                    for r in branches:
                        after = evidence.cert(r)
                        for q, item in sub["queries"].items():
                            if certified(sub, q):
                                check(
                                    item["answer"] == after["queries"][q]["answer"],
                                    "unaffected answer",
                                )
                    for pair in affected:
                        edits.append(
                            {
                                "node": index,
                                "probe": p,
                                "pair": pair,
                                "depth": depth + 1,
                                "probability": weight,
                                "success": passed,
                                "by_bit": branches,
                                "deletion": ref,
                                "frozen": evidence.root,
                            }
                        )
            for y, child in enumerate(children):
                possible = tuple(i for i in ids if c.menu[i][p] == y)
                check((child is None) == (not possible), "outcome omission")
                if child is not None:
                    walk(
                        child,
                        records + ((test, y),),
                        weight,
                        steps + len(test[1]),
                        special + (test[2] != s.public["ordinary"]),
                        waste + (not informative),
                        first_use or (depth + 1 if informative else 0),
                    )

    walk(0, evidence.passive, Fraction(1), 0, 0, 0, 0)
    check(verified == len(nodes), "tree coverage")
    if not s.root:
        return {
            "nodes": nodes,
            "verified": verified,
            "conflict": True,
            "calls": 0,
            "false_commitments": 0,
            "curve": [{"calls": 0, "status": "INCONSISTENT"} for _ in range(CAP + 1)],
        }
    if full:
        for pair in pairs:
            check(sum(e["probability"] for e in edits if e["pair"] == pair) <= 1, "edit mass")
    for cap, t in enumerate(totals):
        check(t["mass"] == 1 and t["visible"] == 1, "coverage")
        if full:
            reached = [e for e in edits if e["depth"] <= cap]
            t["paired_edit"] = sum(
                (e["probability"] for e in reached if e["success"]), Fraction()
            ) / len(pairs)
            t["inconclusive"] = sum(
                (e["probability"] for e in reached if not e["success"]), Fraction()
            ) / len(pairs)
            t["absent"] = 1 - t["paired_edit"] - t["inconclusive"]
        if objective and reference is None:
            t["within_one"] = t["solved"]
        if objective is None or objective == "i":
            check(t["rule"] == 0, "impossible full commitment")
    final = totals[-1]
    result = {
        "nodes": nodes,
        "verified": verified,
        "edits": edits,
        "curve": [dict(t) for t in totals],
        "first_useful": dict(first),
        "mean_calls_by_world": [world_calls[i] for i in c.ids],
        "useful_fraction": useful / opportunities if opportunities else None,
        "false_commitments": 0,
        "refused_rule": 1 - final["rule"],
    }
    if full:
        result["qualified"] = all(
            final[k] >= Fraction(19, 20) for k in ("solved", "paired_edit", "within_one")
        )
    if objective == "i":
        result["all_i"] = final["i"] == 1
    return result


def run_family(family, swap=False, reverse=False):
    public = reset_twins.problem(family, swap, reverse)
    c = Checker(public, family, swap, reverse)
    s = Solver(public)
    audit_log = audit(s, c)
    evidence = Evidence(s, c)
    controls = evidence.canonical(family)
    search = Search(s)
    policies = {}
    for policy in ("minimax", *(p for p in POLICIES if p != "minimax")):
        tree = decision_log(search, policy, evidence)
        reference = policies.get("minimax", {}).get("mean_calls_by_world")
        policies[policy] = score(tree, evidence, reference, policy)
    plan = search.describe()
    goal = {"hidden": None, "conflict": None, "partial": "i"}.get(family, "rule")
    check(s.objective == goal and bool(s.root) == (family != "conflict"), "objective")
    fixed = [item["solved"] for item in plan["fixed"]]
    expected = [0, 1, 2, 4, 4] if family == "contingent" else [0] + [c.n if goal else 0] * CAP
    check(fixed == expected, "fixed envelope")
    if family == "contingent":
        expected = [0, 1, 4, 4, 4]
    check(plan["adaptive"] == expected, "adaptive envelope")
    if goal:
        depth = 2 if family == "contingent" else 1
        check(plan["minimax"]["depth"] == depth, "minimax depth")
        for method in ("minimax", "ec2", "eig"):
            result = policies[method]
            check(
                result["curve"][depth]["solved"] == 1 and result.get("qualified", True),
                "exact control",
            )
        check(policies["passive"]["curve"][-1]["solved"] == 0, "passive")
        end = policies["fixed"]["curve"][-1]
        check(
            end["solved"] == 1 and end["calls"] * c.n == plan["fixed"][-1]["calls"], "fixed replay"
        )
    return {
        "public": public,
        "input_sha256": digest(encode(public)),
        "pairs": c.pairs,
        "check": audit_log,
        "submissions": evidence.entries,
        "canonical": controls,
        "edit_comparisons": list(evidence.edits.values()),
        "search": plan,
        "policies": policies,
    }


def layout(swap, reverse):
    start = time.monotonic()
    families = {name: run_family(name, swap, reverse) for name in FAMILIES}
    check(sum(len(f["pairs"]) for f in families.values()) == 8, "pair count")
    check(
        {n for f in families.values() for n in f["check"]["rejected"]}
        == {"table", "separator", "conflict", "survivor"},
        "negative controls",
    )
    qualified = [
        p
        for p in POLICIES
        if all(
            f["policies"][p].get("qualified", True) and f["policies"][p].get("all_i", True)
            for f in families.values()
        )
    ]
    return {
        "swap": swap,
        "reverse": reverse,
        "families": families,
        "qualified": qualified,
        "compute_s": time.monotonic() - start,
    }


def signature(row):
    # Compare complete rules and query outputs in canonical coordinates and
    # numbering, independently of witness choice and policy tie-breaking.
    result = {}
    for name, f in row["families"].items():
        public = f["public"]
        order = slice(None, None, -1 if row["reverse"] else 1)

        def state(x):
            return (0, 2, 1, 3)[x] if row["swap"] else x

        def table(t, order=order):
            return tuple(tuple(state(a[state(i)]) for i in range(4)) for a in t[order])

        def convert(i, public=public):
            return len(public["tables"]) - 1 - i if row["reverse"] else i

        certs = set()
        for entry in f["submissions"]:
            sub = entry["submission"]
            ids = tuple(sorted(map(convert, sub["ids"])))
            outcomes = []
            for key, item in sorted(sub.get("queries", {}).items()):
                ans = item.get("answer")
                if key == "rule" and ans is not None:
                    ans = table(ans)
                outcomes.append((key, item["status"], item.get("permanent"), ans))
            certs.add((ids, tuple(outcomes)))
        result[name] = (tuple(map(table, public["tables"][order])), certs)
    return result


def alarm(*_):
    raise TimeoutError("wall reserve reached")


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (reset_twins, reset_twin_check, reset_twin_search)]
    sources.append(Path(__file__))
    report = {
        "study": "as2-twins",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "cap": CAP,
        "complete": False,
        "outcome": "INCOMPLETE",
        "layouts": [],
    }
    args.out.touch(exist_ok=False)

    def usage():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        report.update(wall_s=time.monotonic() - start, cpu_s=time.process_time(), peak_bytes=peak)
        return peak

    def save():
        usage()
        report["artifact_bytes"] = 0
        while True:
            data = encode(report)
            if len(data) == report["artifact_bytes"]:
                break
            report["artifact_bytes"] = len(data)
        with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.flush()
                if report["complete"] and (usage() >= MEMORY or time.monotonic() - start >= LIMIT):
                    raise TimeoutError("serialization budget")
                os.replace(tmp.name, args.out)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    save()
    previous_handler = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, LIMIT - 10 - (time.monotonic() - start)))
    try:
        for swap, reverse in product((False, True), repeat=2):
            row = layout(swap, reverse)
            if report["layouts"]:
                check(signature(row) == signature(report["layouts"][0]), "relabeling")
            report["layouts"].append(row)
            save()
            if usage() >= MEMORY:
                raise MemoryError("peak RSS")
            if args.smoke:
                break
        report.update(complete=True, outcome="SMOKE" if args.smoke else "DIAGNOSTIC")
        save()
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        limited = isinstance(exc, (TimeoutError, MemoryError))
        report.update(
            complete=False,
            outcome="INCOMPLETE" if limited else "INVALID",
            reason=f"{type(exc).__name__}: {exc}",
        )
        save()
        if not limited:
            raise
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
