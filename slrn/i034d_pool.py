"""I-034d off-query word augmentation of the pilot train pool. No training or file IO.

Selected rows of d1_7of8 and d1_partial_ambig are replaced by a fact-preserving transform of the same row: k background
direct records (u, [b], y) are re-encoded as words (x, [a, b], y) anchored on a retained direct (x, [a], u), b != q_op.
Query, label, target and record count are unchanged; the exact solver certifies the original outcome on the retained
directs alone and with the words added. See docs/exp-i034d.md.
"""

from dataclasses import replace

import numpy as np

from slrn import ec6
from slrn import ec6_solver as solver
from slrn.i034c_probe import require

OFFQ_SLICES = ("d1_7of8", "d1_partial_ambig")
TRANSFORM_TAG = 6151
MAX_ATTEMPTS = 200
K_CYCLE = (1, 2, 3)


def _protected(ep):
    """Query structure: every direct record on the query operation or the query state."""
    return {
        (x, ops)
        for x, ops, _ in ep.observations
        if len(ops) == 1 and (ops[0] == ep.q_op or x == ep.q_s)
    }


def _outcome_ok(ep, obs):
    cert = solver.solve_query(list(obs), ep.q_s, ep.q_op)
    if ep.label == "forced":
        if cert.label != "forced" or cert.value != ep.target:
            return False
        if solver.parallel_derivation_depth(list(obs), ep.q_s, ep.q_op)[0] != ep.proof_depth:
            return False
    elif cert.label != "abstain":
        return False
    solver.verify_certificate(list(obs), ep.q_s, ep.q_op, cert)
    return True


def _certified(ep, retained, new):
    """(a) retained directs alone and (b) retained + words give the original outcome; (b) fits."""
    if not solver.satisfies_all_observations(ep.base_table, list(new)):
        return False
    if any((x, ops) == (ep.q_s, (ep.q_op,)) for x, ops, _ in new):
        return False
    if len({(x, ops) for x, ops, _ in new}) != len(new):
        return False
    return _outcome_ok(ep, retained) and _outcome_ok(ep, new)


def offq_transform(ep, rng, k):
    """Re-encode k background direct records (u, [b], y) as words (x, [a, b], y) anchored on a
    retained direct (x, [a], u). Background: not on the query operation, not on the query state."""
    require(ep.slice_name in OFFQ_SLICES and k in K_CYCLE, "offq: unsupported row")
    require(all(len(ops) == 1 for _, ops, _ in ep.observations), "offq: row already has words")
    obs = list(ep.observations)
    protected = _protected(ep)
    background = [i for i, (x, ops, _) in enumerate(obs) if (x, ops) not in protected]
    for _ in range(MAX_ATTEMPTS):
        # removable: background records with at least one anchor candidate outside themselves
        cand = {i: [j for j, (x2, o2, y2) in enumerate(obs) if j != i and y2 == obs[i][0]]
                for i in background}
        pool_i = [i for i in background if cand[i]]
        if len(pool_i) < k:
            break
        drop = sorted(int(i) for i in rng.choice(pool_i, size=k, replace=False))
        dropped = set(drop)
        new = list(obs)
        keys = {(x, ops) for j, (x, ops, _) in enumerate(obs) if j not in dropped}
        ok = True
        for i in drop:
            anchors = [j for j in cand[i] if j not in dropped]
            if not anchors:
                ok = False
                break
            j = anchors[int(rng.integers(len(anchors)))]
            x, (a,), _u = obs[j]
            _s, (b,), y = obs[i]
            key = (int(x), (int(a), int(b)))
            if key in keys or b == ep.q_op:
                ok = False
                break
            keys.add(key)
            new[i] = (key[0], key[1], int(y))
        if not ok:
            continue
        retained = tuple(o for j, o in enumerate(obs) if j not in dropped)
        new = tuple(new)
        if _certified(ep, retained, new):
            return replace(ep, observations=new)
    raise ValueError(f"offq: no certified transform for {ep.slice_name} row after {MAX_ATTEMPTS}")


def selected_rows(n):
    """Slice-local rows i with i % 2 == (i // 8) % 2, and k = 1 + rank % 3 in ascending order."""
    sel = [i for i in range(n) if i % 2 == (i // ec6.N_STATES) % 2]
    return {i: K_CYCLE[r % 3] for r, i in enumerate(sel)}


def offq_pool(pool, seed):
    """Transform the selected rows of the two offq slices; all other rows untouched."""
    out = list(pool)
    for si, sn in enumerate(OFFQ_SLICES):
        rows = [i for i, ep in enumerate(pool) if ep.slice_name == sn]
        for j, k in selected_rows(len(rows)).items():
            rng = np.random.default_rng([seed, TRANSFORM_TAG, si, j])
            out[rows[j]] = offq_transform(pool[rows[j]], rng, k)
    return out


def offq_singles(singles, seed=None, tag=TRANSFORM_TAG + 1):
    """Offq-format check singles: every row transformed, k = 1 + i % 3."""
    res = {}
    for si, sn in enumerate(OFFQ_SLICES):
        res[sn] = [offq_transform(ep, np.random.default_rng([seed, tag, si, i]), K_CYCLE[i % 3])
                   for i, ep in enumerate(singles[sn])]
    return res


def word_census(pool):
    """Per slice: rows, rows with words, words, off-query words (last op != q_op), k histogram."""
    res = {}
    for ep in pool:
        c = res.setdefault(ep.slice_name, {"rows": 0, "rows_with_words": 0, "words": 0,
                                           "offq_words": 0, "k_hist": {}})
        w = [ops for _, ops, _ in ep.observations if len(ops) > 1]
        off = sum(ops[-1] != ep.q_op for ops in w)
        c["rows"] += 1
        c["rows_with_words"] += bool(w)
        c["words"] += len(w)
        c["offq_words"] += off
        c["k_hist"][str(off)] = c["k_hist"].get(str(off), 0) + 1
    return res
