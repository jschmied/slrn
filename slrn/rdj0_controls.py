"""RD-J0 planted finite alternatives, goal checks and leakage challenges."""

import numpy as np

from . import rdj0_fit as fit
from . import rdj0_world as w
from . import x5g0_fit as g0
from .frozen_study import check


def decision(evidence, alternatives, futures, reason, answer=None):
    """Require the same decision in either candidate order."""
    for order in (slice(None), slice(None, None, -1)):
        status, y = fit.consensus(evidence, alternatives[order], futures[order])
        check(status == reason, "finite class decision")
        if answer is None:
            check(y is None, "fabricated certainty")
        else:
            check(y is not None and abs(y - answer).max() <= w.TOL, "history answer")
    return reason


def witnesses(paths, goal):
    return [k for k, end in paths.items() if abs(goal - end).max() <= w.TOL]


def ambiguity(law, r, frame):
    # Two possible initial states under a sensor that folds the sign of x.
    hidden = np.array([[0.5, 0.55], [-0.5, 0.55]])

    def folded(state):
        s = state.copy()
        s[:, 0] = abs(s[:, 0])
        return r.render(s)

    start = folded(hidden)
    op = np.tile([0.5, 0.0], (2, 1)) @ frame

    def step(state, a):
        return w.truth(law, state, a[:, None, :], frame)[:, 0]

    prev = step(hidden, -op)
    check(abs(step(prev, op) - hidden).max() < w.TOL, "invalid history")
    past = folded(prev)
    future = folded(step(hidden, op))
    check(np.array_equal(*start) and np.linalg.norm(future[0] - future[1]) > 0.01, "alias")
    visible = np.column_stack([start, op])
    history = np.column_stack([past, op, visible])
    out = {}
    out["alias"] = decision(visible[0], visible, future, "ambiguous")
    # Same goal observation and single allowed action. The two branches disagree on feasibility.
    feasible = (abs(future - future[0]).max(1) <= w.TOL).astype(float)[:, None]
    check(feasible.ravel().tolist() == [1, 0], "branch twins")
    out["branch"] = decision(visible[0], visible, feasible, "ambiguous")
    for j in (0, 1):
        out[f"history_{j}"] = decision(history[j], history, future, "agreed", future[j])
        out[f"goal_{j}"] = decision(history[j], history, feasible, "agreed", feasible[j])

    # Distinct laws in public coordinates. Reversing the hidden first action axis
    # changes nothing on the calibration line, but changes the held continuation.
    starts = np.array([[0.1, 0.4], [-0.2, 0.3], [0.3, -0.6], [-0.7, -0.5]])
    actions = np.column_stack([np.zeros(4), [-0.6, -0.2, 0.2, 0.6]]) @ frame
    flipped = np.diag([-1.0, 1.0]) @ frame

    def response(f, x, a):
        return r.render(w.truth(law, x, a[:, None, :], f)[:, 0])

    candidates = np.stack([response(f, starts, actions) for f in (frame, flipped)])
    targets = np.stack([response(f, hidden[:1], op[:1]) for f in (frame, flipped)])
    gap = float(abs(targets[0] - targets[1]).max())
    check(abs(candidates[0] - candidates[1]).max() < w.TOL and gap > 0.01, "rule twins")
    out["two_rules"] = decision(candidates[0], candidates, targets, "ambiguous")
    out["impossible"] = decision(candidates[0] + 1.0, candidates, targets, "inconsistent")
    for j in (0, 1):
        richer = np.concatenate((candidates, targets), axis=1)
        # Disclose one distinguishing transition, test on a different state.
        next_targets = np.stack([response(f, hidden[1:], op[:1]) for f in (frame, flipped)])
        out[f"resolved_{j}"] = decision(richer[j], richer, next_targets, "agreed", next_targets[j])
    out["rule_gap"] = gap
    # Reflect the encoder and decoder but omit conjugation of the operator.
    # Reconstruction and latent norm are perfect. Calibration lives in a fixed set.
    h = np.diag([1.0, -1.0])
    axis = np.column_stack([starts[:, 0], np.zeros(4)])
    fixed = np.array([0.4, -0.4] if law == "rotation" else [0.4, 0.0]) @ frame

    def latent_error(x, a):
        z = r.inverse(r.render(x)) @ h
        check(abs(z @ h - x).max() < w.TOL, "latent reconstruction")
        wrong = r.render(step(z, a) @ h)
        return float(abs(wrong - r.render(step(x, a))).max())

    train = latent_error(axis, np.tile(fixed, (4, 1)))
    test = latent_error(hidden, op)
    check(train < w.TOL and test > 0.01, "wrong latent accepted")
    out["wrong_consistent"] = {"calibration_max": train, "held_max": test, "rejected": True}
    return out


def leakage(rows, rng):
    x, a, y = rows[:, :8], rows[:, 8:10], rows[:, 10:]
    check(fit.check_function(rows[:, :10], y) == "unverified", "ordinary packet")
    repeated = np.vstack([rows[:, :10]] * 2)
    random = np.vstack([y, y[rng.permutation(len(y))]])
    # A systematically reversed action label mixed with the original packet.
    misleading = np.vstack([rows[:, :10], np.column_stack([x, -a])])
    # Use exact observed opposite action values to avoid roundoff in the grid.
    vals = np.unique(a)
    misleading[len(y) :, 8:] = vals[::-1][np.searchsorted(vals, a)]
    probes = {
        "random_replies": (repeated, random),
        "misleading_actions": (misleading, np.vstack([y, y])),
        "collapsed": (np.column_stack([np.zeros_like(x), a]), y),
        "label_only": (a, y),
        "no_action": (x, y),
        "format_only": (np.zeros((len(y), 1)), y),
    }
    out = {k: fit.check_function(i, t) for k, (i, t) in probes.items()}
    check(set(out.values()) == {"contradiction"}, "shortcut accepted")
    return out


def span_controls():
    # Reuse G0's four-row affine identifier on its own declared domain.
    full = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    line = np.column_stack((np.arange(4), np.zeros(4)))
    result = {}
    for name, x in (("full", full), ("line", line)):
        samples = {
            k: np.column_stack([x, x + delta])
            for k, delta in zip(("u", "v"), np.eye(2), strict=True)
        }
        p, audit = g0.infer(samples, "C")
        check((p is None) == (name == "line"), "G0 rank decision")
        result[name] = audit
    return result
