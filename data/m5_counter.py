"""M5 unbounded integer counter task (inc / dec / noop) separating length vs depth extrapolation.

Tokens:
  0: inc  (+1)
  1: dec  (-1)
  2: noop (0)

Training uses L in [8, 64] with |depth| <= 16 (balanced signed walks, cancellation-heavy returns,
and matched +-d excursions). Evaluation separates:
  - id_L64:                L=64,  |d| <= 16  (in-distribution)
  - long_same_depth_L*:    L in {128, 256, 512}, |d| <= 16 (longer strings within trained depth)
  - heldout_depth_L64:     L=64,  |d| in [20, 48] (higher counts at equal trained length)
  - heldout_depth_L*:      L in {128, 256, 512}, unseen larger depths up to +-256
  - pure_runs:             exact inc^L and dec^L for L in {16, 64, 128, 256, 512}
"""

import numpy as np

INC, DEC, NOOP = 0, 1, 2
TRAIN_MAX_DEPTH = 16


def exact_depth(x):
    """Exact integer depth = count(inc) - count(dec) for token array [B, L]."""
    x = np.asarray(x, dtype=np.int64)
    return (x == INC).sum(axis=1) - (x == DEC).sum(axis=1)


def _word_with_target(rng, length, target, *, max_noop_frac=0.35):
    """Construct a random token sequence of exact `length` and exact final sum `target`."""
    abs_t = abs(target)
    if abs_t > length:
        raise ValueError(f"|target|={abs_t} exceeds length={length}")
    rem = length - abs_t
    max_noops = min(rem, int(length * max_noop_frac))
    # Choose number of noops such that rem - n_noop is even (for balanced inc/dec cancellation pairs).
    valid_noops = np.arange(rem % 2, max_noops + 1, 2)
    n_noop = int(rng.choice(valid_noops)) if len(valid_noops) else rem % 2
    n_pairs = (rem - n_noop) // 2
    n_inc = n_pairs + (abs_t if target > 0 else 0)
    n_dec = n_pairs + (abs_t if target < 0 else 0)
    assert n_inc + n_dec + n_noop == length and n_inc - n_dec == target
    arr = np.empty(length, dtype=np.int64)
    arr[:n_inc] = INC
    arr[n_inc : n_inc + n_dec] = DEC
    arr[n_inc + n_dec :] = NOOP
    rng.shuffle(arr)
    return arr


def make_panel(rng, count, length, min_abs_depth, max_abs_depth, *, include_zero=False):
    """Generate `count` sequences with matched positive/negative signed targets."""
    if count % 2 != 0:
        raise ValueError("panel count must be even for signed balance")
    half = count // 2
    if include_zero:
        mags = rng.integers(min_abs_depth, max_abs_depth + 1, size=half)
        # Keep signed symmetry: pair +m and -m (0 pairs with 0).
        targets = np.concatenate([mags, -mags])
    else:
        lo = max(1, min_abs_depth)
        mags = rng.integers(lo, max_abs_depth + 1, size=half)
        targets = np.concatenate([mags, -mags])
    rng.shuffle(targets)
    x = np.stack([_word_with_target(rng, length, int(t)) for t in targets], axis=0)
    y = exact_depth(x)
    assert np.array_equal(y, targets)
    return {"x": x, "y": y}


def make_train_batches(seed, steps, batch_size):
    """Deterministic training stream: L in {16, 24, 32, 48, 64}, |d| <= 16, cancellation-heavy."""
    rng = np.random.default_rng(seed)
    lengths = (16, 24, 32, 48, 64)
    batches = []
    for i in range(steps):
        length = lengths[i % len(lengths)]
        max_d = min(TRAIN_MAX_DEPTH, length // 2)
        # Half broad trained depth [0, max_d], half cancellation-heavy near-zero [0, 4].
        half = batch_size // 2
        if half % 2 != 0:
            raise ValueError("batch_size must be divisible by 4")
        p1 = make_panel(rng, half, length, 0, max_d, include_zero=True)
        p2 = make_panel(rng, batch_size - half, length, 0, min(4, max_d), include_zero=True)
        x = np.concatenate([p1["x"], p2["x"]], axis=0)
        y = np.concatenate([p1["y"], p2["y"]], axis=0)
        perm = rng.permutation(len(x))
        batches.append({"x": x[perm], "y": y[perm]})
    return batches


def make_eval_panels(seed, count):
    """Separated evaluation panels isolating length, depth, cancellation, and pure monotone runs."""
    rng = np.random.default_rng(seed)
    panels = {
        "id_L64": make_panel(rng, count, 64, 0, TRAIN_MAX_DEPTH, include_zero=True),
        "long_same_depth_L128": make_panel(rng, count, 128, 0, TRAIN_MAX_DEPTH, include_zero=True),
        "long_same_depth_L256": make_panel(rng, count, 256, 0, TRAIN_MAX_DEPTH, include_zero=True),
        "long_same_depth_L512": make_panel(rng, count, 512, 0, TRAIN_MAX_DEPTH, include_zero=True),
        "heldout_depth_L64": make_panel(rng, count, 64, 20, 48, include_zero=False),
        "heldout_depth_L128": make_panel(rng, count, 128, 24, 64, include_zero=False),
        "heldout_depth_L256": make_panel(rng, count, 256, 32, 128, include_zero=False),
        "heldout_depth_L512": make_panel(rng, count, 512, 64, 256, include_zero=False),
    }
    pure = {}
    for length in (16, 64, 128, 256, 512):
        x = np.stack(
            [np.full(length, INC, dtype=np.int64), np.full(length, DEC, dtype=np.int64)],
            axis=0,
        )
        pure[str(length)] = {"x": x, "y": np.array([length, -length], dtype=np.int64)}
    return panels, pure
