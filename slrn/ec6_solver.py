"""Exact 3-label order-8 Latin table solver with certified witnesses and parallel proof depth.

Visible hypothesis class (#6239 Rule 2): all 8x8 Latin squares T[op, state] = next_state
on {0..7} x {0..7} compatible with the observed transitions and word endpoints:
    W(s, [a_0, ..., a_{L-1}]) = T[a_{L-1}, ... T[a_0, s] ...].
No hidden group law, identity element, catalogue, or generator rejection rule is used.
"""

from dataclasses import dataclass

N_STATES = 8
FULL_MASK = 0xFF
SINGLE_TO_VAL = {1 << v: v for v in range(N_STATES)}


@dataclass(frozen=True)
class QueryCertificate:
    """Independently verifiable 3-label certificate for a query (q_s, q_op)."""

    label: str  # "forced", "abstain", or "inconsistent"
    value: int | None
    witness_1: tuple[tuple[int, ...], ...] | None
    witness_2: tuple[tuple[int, ...], ...] | None
    nodes_searched: int


def eval_word_on_table(table, s_start, ops):
    """Evaluate W(s_start, ops) = T[a_{L-1}, ... T[a_0, s_start] ...]."""
    cur = int(s_start)
    for op in ops:
        cur = int(table[int(op)][cur])
    return cur


def is_valid_latin_table(table):
    """Return True iff table is a valid 8x8 Latin square over 0..7."""
    if len(table) != N_STATES:
        return False
    expected = set(range(N_STATES))
    for u in range(N_STATES):
        row = table[u]
        if len(row) != N_STATES or set(int(x) for x in row) != expected:
            return False
    for s in range(N_STATES):
        if {int(table[u][s]) for u in range(N_STATES)} != expected:
            return False
    return True


def satisfies_all_observations(table, observations):
    """Return True iff every observation (s_start, ops, s_end) holds on table."""
    for s_start, ops, s_end in observations:
        if eval_word_on_table(table, s_start, ops) != int(s_end):
            return False
    return True


def _validate_observations(observations):
    clean = []
    for s_start, ops, s_end in observations:
        s0 = int(s_start)
        y = int(s_end)
        ops_t = tuple(int(o) for o in ops)
        if not (0 <= s0 < N_STATES and 0 <= y < N_STATES):
            raise ValueError(f"state out of bounds in observation {(s0, ops_t, y)}")
        if not (1 <= len(ops_t) <= 4) or any(not (0 <= o < N_STATES) for o in ops_t):
            raise ValueError(f"bad ops in observation {(s0, ops_t, y)}")
        clean.append((s0, ops_t, y))
    return clean


def _iter_bits(mask):
    while mask:
        lsb = mask & -mask
        yield SINGLE_TO_VAL[lsb]
        mask ^= lsb


def _propagate(dom, words):
    """Sound constraint propagation on 64 8-bit domains; returns False on contradiction."""
    changed = True
    while changed:
        changed = False
        # 1. Row and column singleton elimination + hidden singles.
        for u in range(N_STATES):
            base = u * N_STATES
            fixed = 0
            at_least_1 = 0
            at_least_2 = 0
            for s in range(N_STATES):
                m = dom[base + s]
                if m == 0:
                    return False
                at_least_2 |= at_least_1 & m
                at_least_1 |= m
                if (m & (m - 1)) == 0:
                    if fixed & m:
                        return False
                    fixed |= m
            if at_least_1 != FULL_MASK:
                return False
            if fixed:
                for s in range(N_STATES):
                    m = dom[base + s]
                    if (m & (m - 1)) != 0:
                        nm = m & ~fixed
                        if nm == 0:
                            return False
                        if nm != m:
                            dom[base + s] = nm
                            changed = True
            uniq = at_least_1 & ~at_least_2
            if uniq:
                for s in range(N_STATES):
                    m = dom[base + s]
                    hit = m & uniq
                    if hit and hit != m:
                        if (hit & (hit - 1)) != 0:
                            return False
                        dom[base + s] = hit
                        changed = True

        for s in range(N_STATES):
            fixed = 0
            at_least_1 = 0
            at_least_2 = 0
            for u in range(N_STATES):
                m = dom[u * N_STATES + s]
                if m == 0:
                    return False
                at_least_2 |= at_least_1 & m
                at_least_1 |= m
                if (m & (m - 1)) == 0:
                    if fixed & m:
                        return False
                    fixed |= m
            if at_least_1 != FULL_MASK:
                return False
            if fixed:
                for u in range(N_STATES):
                    idx = u * N_STATES + s
                    m = dom[idx]
                    if (m & (m - 1)) != 0:
                        nm = m & ~fixed
                        if nm == 0:
                            return False
                        if nm != m:
                            dom[idx] = nm
                            changed = True
            uniq = at_least_1 & ~at_least_2
            if uniq:
                for u in range(N_STATES):
                    idx = u * N_STATES + s
                    m = dom[idx]
                    hit = m & uniq
                    if hit and hit != m:
                        if (hit & (hit - 1)) != 0:
                            return False
                        dom[idx] = hit
                        changed = True

        # 2. Forward/backward arc propagation on multi-step words (L >= 2).
        for s0, ops, s_end in words:
            k = len(ops)
            fwd = [0] * (k + 1)
            fwd[0] = 1 << s0
            for t in range(k):
                base = ops[t] * N_STATES
                nxt = 0
                cur = fwd[t]
                while cur:
                    lsb = cur & -cur
                    nxt |= dom[base + SINGLE_TO_VAL[lsb]]
                    cur ^= lsb
                if nxt == 0:
                    return False
                fwd[t + 1] = nxt
            end_bit = 1 << s_end
            if (fwd[k] & end_bit) == 0:
                return False
            bwd = [0] * (k + 1)
            bwd[k] = end_bit
            for t in range(k - 1, -1, -1):
                base = ops[t] * N_STATES
                target = bwd[t + 1]
                prv = 0
                cur = fwd[t]
                while cur:
                    lsb = cur & -cur
                    if dom[base + SINGLE_TO_VAL[lsb]] & target:
                        prv |= lsb
                    cur ^= lsb
                if prv == 0:
                    return False
                bwd[t] = prv
            if (bwd[0] & (1 << s0)) == 0:
                return False
            for t in range(k):
                base = ops[t] * N_STATES
                bt = bwd[t]
                bt1 = bwd[t + 1]
                if (bt & (bt - 1)) == 0:
                    idx = base + SINGLE_TO_VAL[bt]
                    nm = dom[idx] & bt1
                    if nm == 0:
                        return False
                    if nm != dom[idx]:
                        dom[idx] = nm
                        changed = True
                if (bt1 & (bt1 - 1)) == 0:
                    # Value in bt1 must occur in row ops[t] within columns of bt.
                    for c in range(N_STATES):
                        if (bt & (1 << c)) == 0:
                            idx = base + c
                            nm = dom[idx] & ~bt1
                            if nm == 0:
                                return False
                            if nm != dom[idx]:
                                dom[idx] = nm
                                changed = True
    return True


def _find_completion(observations, *, extra_forbid=None, prefer=None):
    """Exhaustive bitmask MRV backtracking search (zero timeout heuristics)."""
    clean = _validate_observations(observations)
    dom = [FULL_MASK] * (N_STATES * N_STATES)
    words = []
    word_ops = set()
    for s0, ops, y in clean:
        if len(ops) == 1:
            idx = ops[0] * N_STATES + s0
            dom[idx] &= 1 << y
            if dom[idx] == 0:
                return None, 1
        else:
            words.append((s0, ops, y))
            word_ops.update(ops)
    if extra_forbid is not None:
        fu, fs, fv = extra_forbid
        idx = int(fu) * N_STATES + int(fs)
        dom[idx] &= ~(1 << int(fv))
        if dom[idx] == 0:
            return None, 1

    prefer_idx = None if prefer is None else int(prefer[0]) * N_STATES + int(prefer[1])
    nodes = [0]

    def _dfs(cur_dom):
        nodes[0] += 1
        if not _propagate(cur_dom, words):
            return None
        best_idx = -1
        best_key = (99, 99, 99)
        for idx in range(64):
            m = cur_dom[idx]
            if (m & (m - 1)) != 0:
                bc = m.bit_count()
                u = idx // N_STATES
                # MRV; tie-break toward query cell, then cells in word rows, then index.
                key = (bc, 0 if idx == prefer_idx else (1 if u in word_ops else 2), idx)
                if key < best_key:
                    best_key = key
                    best_idx = idx
        if best_idx == -1:
            table = tuple(
                tuple(SINGLE_TO_VAL[cur_dom[u * N_STATES + s]] for s in range(N_STATES))
                for u in range(N_STATES)
            )
            if is_valid_latin_table(table) and satisfies_all_observations(table, clean):
                return table
            return None
        m = cur_dom[best_idx]
        for v in _iter_bits(m):
            nxt = cur_dom.copy()
            nxt[best_idx] = 1 << v
            res = _dfs(nxt)
            if res is not None:
                return res
        return None

    return _dfs(dom), nodes[0]


def solve_query(observations, q_s, q_op):
    """Exact certified 3-label solver for query (q_s, q_op) under all 8x8 Latin tables."""
    qs, qo = int(q_s), int(q_op)
    if not (0 <= qs < N_STATES and 0 <= qo < N_STATES):
        raise ValueError(f"query out of bounds: {(qs, qo)}")
    w1, n1 = _find_completion(observations, prefer=(qo, qs))
    if w1 is None:
        return QueryCertificate("inconsistent", None, None, None, n1)
    v1 = int(w1[qo][qs])
    w2, n2 = _find_completion(observations, extra_forbid=(qo, qs, v1), prefer=(qo, qs))
    if w2 is None:
        return QueryCertificate("forced", v1, w1, None, n1 + n2)
    return QueryCertificate("abstain", None, w1, w2, n1 + n2)


def verify_certificate(observations, q_s, q_op, cert):
    """Validate a QueryCertificate via direct witness checks + exhaustive negative rechecking.

    Raises ValueError on any defect. Positive witnesses are checked directly against Latin
    axioms and all observations; negative branches (`inconsistent` non-existence, `forced`
    uniqueness) rerun the exhaustive bitmask MRV search.
    """
    qs, qo = int(q_s), int(q_op)
    clean = _validate_observations(observations)
    if cert.label == "inconsistent":
        if cert.value is not None or cert.witness_1 is not None or cert.witness_2 is not None:
            raise ValueError("inconsistent certificate must carry no value/witnesses")
        w, _ = _find_completion(clean, prefer=(qo, qs))
        if w is not None:
            raise ValueError("inconsistent certificate refuted by valid Latin completion")
        return True
    if cert.label == "forced":
        if cert.value is None or not (0 <= int(cert.value) < N_STATES):
            raise ValueError("forced certificate missing valid value")
        if cert.witness_1 is None or cert.witness_2 is not None:
            raise ValueError("forced certificate must carry witness_1 only")
        if not is_valid_latin_table(cert.witness_1):
            raise ValueError("forced witness_1 is not a valid 8x8 Latin table")
        if not satisfies_all_observations(cert.witness_1, clean):
            raise ValueError("forced witness_1 violates observations")
        if int(cert.witness_1[qo][qs]) != int(cert.value):
            raise ValueError("forced witness_1 disagrees with certified value")
        alt, _ = _find_completion(clean, extra_forbid=(qo, qs, int(cert.value)), prefer=(qo, qs))
        if alt is not None:
            raise ValueError("forced certificate refuted by alternative valid Latin completion")
        return True
    if cert.label == "abstain":
        if cert.value is not None or cert.witness_1 is None or cert.witness_2 is None:
            raise ValueError("abstain certificate must carry two witnesses and value=None")
        for tag, w in (("witness_1", cert.witness_1), ("witness_2", cert.witness_2)):
            if not is_valid_latin_table(w):
                raise ValueError(f"abstain {tag} is not a valid 8x8 Latin table")
            if not satisfies_all_observations(w, clean):
                raise ValueError(f"abstain {tag} violates observations")
        if int(cert.witness_1[qo][qs]) == int(cert.witness_2[qo][qs]):
            raise ValueError("abstain witnesses agree on query cell")
        return True
    raise ValueError(f"unknown certificate label: {cert.label}")


def query_support_values(observations, q_s, q_op):
    """Offline exact projected query support V(O, q) subseteq {0..7} under 8x8 Latin tables.

    For each v in 0..7, tests exact Latin feasibility with the direct fact (q_s, (q_op,), v)
    appended. Strictly offline diagnostic (never fed to any neural inducer).
    """
    qs, qo = int(q_s), int(q_op)
    if not (0 <= qs < N_STATES and 0 <= qo < N_STATES):
        raise ValueError(f"query out of bounds: {(qs, qo)}")
    clean = _validate_observations(observations)
    feasible = []
    for v in range(N_STATES):
        w, _ = _find_completion(clean + [(qs, (qo,), v)], prefer=(qo, qs))
        if w is not None:
            feasible.append(v)
    return tuple(feasible)


def query_support_size(observations, q_s, q_op):
    """Offline exact projected support cardinality |V(O, q)| in 0..8."""
    return len(query_support_values(observations, q_s, q_op))


def parallel_derivation_depth(observations, q_s, q_op, *, latin_only=False):
    """Minimum parallel derivation rounds in fixed rule set R_parallel from round-0 direct facts.

    Returns (depth, derived_value, contradiction):
      - depth == 0: directly observed at round 0.
      - depth >= 1: first deduced as singleton at parallel round `depth`.
      - depth is None: R_parallel reached fixed point without deducing query cell.
    Kept strictly separate from semantic uniqueness (`solve_query`).
    """
    qs, qo = int(q_s), int(q_op)
    clean = _validate_observations(observations)
    dom = [FULL_MASK] * (N_STATES * N_STATES)
    words = []
    for s0, ops, y in clean:
        if len(ops) == 1:
            idx = ops[0] * N_STATES + s0
            dom[idx] &= 1 << y
            if dom[idx] == 0:
                return None, None, True
        else:
            words.append((s0, ops, y))

    q_idx = qo * N_STATES + qs
    if (dom[q_idx] & (dom[q_idx] - 1)) == 0:
        return 0, SINGLE_TO_VAL[dom[q_idx]], False

    max_rounds = N_STATES * N_STATES * N_STATES + 1
    for rnd in range(1, max_rounds):
        prev = dom
        nxt = prev.copy()
        # Rule 1a/1b: Latin row elimination + hidden singles from snapshot `prev`.
        for u in range(N_STATES):
            base = u * N_STATES
            fixed = 0
            at1 = 0
            at2 = 0
            for s in range(N_STATES):
                m = prev[base + s]
                at2 |= at1 & m
                at1 |= m
                if (m & (m - 1)) == 0:
                    if fixed & m:
                        return None, None, True
                    fixed |= m
            if at1 != FULL_MASK:
                return None, None, True
            uniq = at1 & ~at2
            for s in range(N_STATES):
                m = prev[base + s]
                if (m & (m - 1)) != 0 and fixed:
                    nxt[base + s] &= ~fixed
                hit = m & uniq
                if hit:
                    if (hit & (hit - 1)) != 0:
                        return None, None, True
                    nxt[base + s] &= hit

        # Rule 1c/1d: Latin column elimination + hidden singles from snapshot `prev`.
        for s in range(N_STATES):
            fixed = 0
            at1 = 0
            at2 = 0
            for u in range(N_STATES):
                m = prev[u * N_STATES + s]
                at2 |= at1 & m
                at1 |= m
                if (m & (m - 1)) == 0:
                    if fixed & m:
                        return None, None, True
                    fixed |= m
            if at1 != FULL_MASK:
                return None, None, True
            uniq = at1 & ~at2
            for u in range(N_STATES):
                idx = u * N_STATES + s
                m = prev[idx]
                if (m & (m - 1)) != 0 and fixed:
                    nxt[idx] &= ~fixed
                hit = m & uniq
                if hit:
                    if (hit & (hit - 1)) != 0:
                        return None, None, True
                    nxt[idx] &= hit

        # Rule 2: Parallel word forward/backward arc propagation from snapshot `prev`.
        if not latin_only:
            for s0, ops, s_end in words:
                k = len(ops)
                fwd = [0] * (k + 1)
                fwd[0] = 1 << s0
                for t in range(k):
                    base = ops[t] * N_STATES
                    out = 0
                    cur = fwd[t]
                    while cur:
                        lsb = cur & -cur
                        out |= prev[base + SINGLE_TO_VAL[lsb]]
                        cur ^= lsb
                    if out == 0:
                        return None, None, True
                    fwd[t + 1] = out
                end_bit = 1 << s_end
                if (fwd[k] & end_bit) == 0:
                    return None, None, True
                bwd = [0] * (k + 1)
                bwd[k] = end_bit
                for t in range(k - 1, -1, -1):
                    base = ops[t] * N_STATES
                    target = bwd[t + 1]
                    prv = 0
                    cur = fwd[t]
                    while cur:
                        lsb = cur & -cur
                        if prev[base + SINGLE_TO_VAL[lsb]] & target:
                            prv |= lsb
                        cur ^= lsb
                    if prv == 0:
                        return None, None, True
                    bwd[t] = prv
                for t in range(k):
                    base = ops[t] * N_STATES
                    bt = bwd[t]
                    bt1 = bwd[t + 1]
                    if (bt & (bt - 1)) == 0:
                        nxt[base + SINGLE_TO_VAL[bt]] &= bt1
                    if (bt1 & (bt1 - 1)) == 0:
                        for c in range(N_STATES):
                            if (bt & (1 << c)) == 0:
                                nxt[base + c] &= ~bt1

        if any(m == 0 for m in nxt):
            return None, None, True
        if (nxt[q_idx] & (nxt[q_idx] - 1)) == 0:
            return rnd, SINGLE_TO_VAL[nxt[q_idx]], False
        if nxt == prev:
            return None, None, False
        dom = nxt
    raise RuntimeError("parallel_derivation_depth exhausted monotone fixed-point bound")
