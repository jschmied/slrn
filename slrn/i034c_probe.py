"""I-034c train-only counterfactuals and paired reductions. No training or file IO."""

from dataclasses import replace
from itertools import chain

import numpy as np

from slrn import ec6, ec6_diag
from slrn import ec6_solver as solver

BINDING = "pair_d2_binding_swap"
D2 = "d2_hop1"
VIEWS = ("original", "renamed", "shuffled", "joint")
ORDERS = ("raw", "common", "independent")
N_DRAW = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def augment(ep, rng, rename, shuffle):
    """Match relabel_episode's random stream even when either transform is off."""
    s, u = rng.permutation(8), rng.permutation(8)
    if not rename:
        s = u = np.arange(8)
    obs = [(int(s[x]), tuple(int(u[i]) for i in ops), int(s[y])) for x, ops, y in ep.observations]
    shuffled = obs.copy()
    rng.shuffle(shuffled)
    table = np.asarray(ep.base_table)
    table = s[table[np.ix_(np.argsort(u), np.argsort(s))]]
    result = replace(
        ep,
        observations=tuple(shuffled if shuffle else obs),
        q_s=int(s[ep.q_s]),
        q_op=int(u[ep.q_op]),
        target=int(s[ep.target]) if ep.target < 8 else 8,
        base_table=tuple(tuple(map(int, row)) for row in table),
    )
    return result, np.append(s, 8)


def views(singles, seed):
    """Map old class -> new column. Twin members get the same transformations."""
    result = {}
    for view in VIEWS:
        for i, sn in enumerate(ec6.SLICES_TRAIN):
            stream = ec6.SLICES_TRAIN.index(D2) if sn == "d2_ambig" else i
            rng = np.random.default_rng([seed, 113, stream])
            eps, cols = zip(
                *(
                    augment(e, rng, view in ("renamed", "joint"), view in ("shuffled", "joint"))
                    for e in singles[sn]
                )
            )
            result[view, sn] = list(eps), np.stack(cols)
    return result


def _anchors(ep):
    obs = ep.observations
    direct = {(x, ops[0]): y for x, ops, y in obs if len(ops) == 1}
    words = sorted((x, ops) for x, ops, _ in obs if len(ops) == 2)
    require(
        len(obs) == 13
        and len(direct) == 10
        and len(set(words)) == 3
        and sum(op == ep.q_op for _, op in direct) == 7
        and (ep.q_s, ep.q_op) not in direct
        and ep.label == "forced",
        "invalid binding context",
    )
    replacements = {}
    for x, (a, b) in words:
        require((x, a) in direct and b != ep.q_op, "missing anchor or leaking rewrite")
        replacements[x, (a, b)] = (direct[x, a], (b,))
    return replacements


def _fill_keys(pair, rng):
    # Same keys on both sides. Avoid the query row/column and the word-ending op.
    sides = [pair.side_a[2], pair.side_b[2]]
    banned = {sides[0].q_op}
    keys = set()
    for ep in sides:
        for x, ops, _ in ep.observations:
            if len(ops) == 2:
                banned.add(ops[-1])
            else:
                keys.add((x, ops[0]))
    candidates = [
        (s, u)
        for s in range(8)
        for u in range(8)
        if s != sides[0].q_s and u not in banned and (s, u) not in keys
    ]
    rng.shuffle(candidates)
    chosen = []
    for s, u in candidates:
        # Even with three derived directs, keep the added evidence sparse.
        if all(x != s for x, _ in chosen) and sum(y == u for _, y in chosen) < 3:
            chosen.append((s, u))
            if len(chosen) == 7:
                return chosen
    raise ValueError("short filler set")


def rewrites(ep, fillers=()):
    """All eight masks, changing word slots in key order. Preserve the certified query."""
    repl = _anchors(ep)
    extra = [(x, (u,), ep.base_table[u][x]) for x, u in fillers]
    keys = list(repl)
    for mask in range(8):
        obs = []
        for x, ops, y in ep.observations:
            key = x, ops
            if key in repl and mask & (1 << keys.index(key)):
                x, ops = repl[key]
            obs.append((x, ops, y))
        obs.extend(extra)
        require(
            len({(x, o) for x, o, _ in obs}) == len(obs)
            and all((x, o) != (ep.q_s, (ep.q_op,)) for x, o, _ in obs)
            and solver.satisfies_all_observations(ep.base_table, obs),
            "invalid rewrite",
        )
        cert = solver.solve_query(obs, ep.q_s, ep.q_op)
        solver.verify_certificate(obs, ep.q_s, ep.q_op, cert)
        require(cert.label == "forced" and cert.value == ep.target, "changed untouched target")
        yield replace(ep, observations=tuple(obs))


def binding_panel(pairs, seed):
    """Keys give length, order, draw, mask. Rows are pair-major, then A/B."""
    panel = {}
    for i, pair in enumerate(pairs):
        sides = pair.side_a[2], pair.side_b[2]
        ec6_diag._assert_train_family_only(sides)
        require(len({(e.q_s, e.q_op, e.target) for e in sides}) == 1, "unmatched queries")
        originals = [[(x, ops) for x, ops, _ in e.observations] for e in sides]
        require(sorted(originals[0]) == sorted(originals[1]), "unmatched keys")
        fillers = _fill_keys(pair, np.random.default_rng([seed, i, 401]))
        for n, extra in ((13, ()), (20, fillers)):
            # Align by pre-rewrite keys. Never sort on possibly changed output values.
            base = [
                np.array(sorted(range(13), key=keys.__getitem__) + list(range(13, n)))
                for keys in originals
            ]
            identity = np.arange(n)
            permutations = [("raw", 0, [identity, identity])]
            for draw in range(N_DRAW):
                rng = np.random.default_rng([seed, i, 402, n, draw])
                common = rng.permutation(n)
                permutations.append(("common", draw, [b[common] for b in base]))
                permutations.append(("independent", draw, [b[rng.permutation(n)] for b in base]))
            for side, e in enumerate(sides):
                for mask, variant in enumerate(rewrites(e, extra)):
                    for order, draw, perm in permutations:
                        key = n, order, draw, mask
                        obs = tuple(variant.observations[j] for j in perm[side])
                        panel.setdefault(key, []).append(replace(variant, observations=obs))
    return panel


def flatten_pairs(pairs):
    return list(chain.from_iterable(p.side_a + p.side_b for p in pairs))


def scores(logits, targets):
    """Abstention is class 8. Count exact out of all items, including abstentions."""
    require(np.isfinite(logits).all(), "nonfinite predictions")
    pred = logits.argmax(-1)
    val = logits[..., :8]
    det = targets != 8
    wrong = (pred != targets) & (pred != 8)
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    stats = {
        "n": int(targets.size),
        "exact": int((pred == targets).sum()),
        "forced": int(((val.argmax(-1) == targets) & det).sum()),
        "abstain": int((pred == 8).sum()),
        "wrong_commit": int(wrong.sum()),
        "high_conf_wrong": int((wrong & (probs.max(-1) >= ec6.HIGH_CONF_THRESH)).sum()),
        "commit_margin": float((val.max(-1) - logits[..., 8]).mean()),
    }
    if det.any():
        z = val[det].copy()
        idx = np.arange(len(z)), targets[det]
        truth = z[idx]
        z[idx] = -np.inf
        stats["value_margin"] = float((truth - z.max(-1)).mean())
    return stats


def reduce_binding(panel, raw):
    # Within each context average over all masks of the same size and order draws.
    # Keep the original pairs paired for the endpoint contrast.
    result = {}
    for n in (13, 20):
        result[str(n)] = {}
        for order in ORDERS:
            counts = {}
            correct = {}
            for words in range(4):
                keys = [k for k in panel if k[:2] == (n, order) and 3 - k[3].bit_count() == words]
                z = np.stack([raw[k] for k in keys]).reshape(len(keys), -1, 2, 9)
                targets = np.array([[e.target for e in panel[k]] for k in keys]).reshape(
                    z.shape[:-1]
                )
                pred = z.argmax(-1)
                ok = (pred == targets).all(-1)
                correct[words] = ok
                counts[str(words)] = {
                    "A": scores(z[:, :, 0], targets[:, :, 0]),
                    "B": scores(z[:, :, 1], targets[:, :, 1]),
                    "both_per_pair": ok.mean(0).tolist(),
                    "both": float(ok.sum(1).mean()),
                    "disagree": float((pred[:, :, 0] != pred[:, :, 1]).sum(1).mean()),
                    "draw_mask_count": len(keys),
                }
            rescues = (correct[0] & ~correct[3]).sum(1)
            harms = (correct[3] & ~correct[0]).sum(1)
            result[str(n)][order] = {
                "by_words": counts,
                "rescues": float(rescues.mean()),
                "harms": float(harms.mean()),
                "net": float((rescues - harms).mean()),
            }
    return result
