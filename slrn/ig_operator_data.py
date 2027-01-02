"""Shallow support fitting, isolated from the accelerator and the model."""

import io
import sys

import numpy as np

from . import ig_shallow_data as batches


def fit_record(t, row):
    # Fit one slot in isolation. No other bank, view flag or query.
    if not np.any(row):
        return np.zeros((3, 4))
    best = None
    for start in t.STARTS:
        sol = t.least_squares(
            lambda p: t.profile(p, [row])[1],
            start,
            bounds=(-t.j.BOUNDS, t.j.BOUNDS),
            max_nfev=60,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        _, res, coeff = t.profile(sol.x, [row])
        loss = float(res @ res)
        if best is None or loss < best[0]:
            best = (loss, sol.x, coeff[0])
        if loss < 1e-15:
            break
    loss, (angle, a, b), coeff = best
    # Append fit to support as a transport format. Only first ten numbers persist.
    return np.r_[np.cos(angle), np.sin(angle), a, b, coeff.ravel(), loss, 0.0].reshape(3, 4)


def augment(t, banks):
    fits = np.empty((*banks.shape[:3], 3, 4))
    for i, bank in enumerate(banks):
        for slot in range(4):
            fits[i, 0, slot] = fit_record(t, bank[0, slot])
            if np.array_equal(bank[0, slot], bank[1, slot]):
                fits[i, 1, slot] = fits[i, 0, slot]
            else:
                fits[i, 1, slot] = fit_record(t, bank[1, slot])
    return np.concatenate([banks, fits], axis=3)


def make(smoke):
    from . import ig_task as t
    from .ig_operator import SEED, SMOKE

    # The generator is isolated. Never generate a long label in this stage.
    t.CAP = 4
    seed = SMOKE if smoke else SEED
    n_train, n_dev = (4, 2) if smoke else (128, 32)
    banks = []
    train = []
    dev = []
    for i in range(n_train + n_dev):
        w, aux = [t.system(seed, 2 * i + j) for j in (0, 1)]
        for hidden in [False, True]:
            rng = np.random.default_rng([seed, 111, i, int(hidden)])
            old, new = t.support(w, hidden)
            other, _ = t.support(aux, hidden)
            banks.append(np.stack([np.concatenate((x, other)) for x in (old, new)]))
            if i < n_train:
                for edit in [False, True]:
                    n = 16 if smoke else 312 + int((i + int(hidden) + int(edit)) % 2 == 0)
                    counts = [n // 3] * 3
                    for k in range(n % 3):
                        counts[(i + int(hidden) + int(edit) + k) % 3] += 1
                    # Bound requested counts per draw even on rare systems.
                    chunks = []
                    while max(counts) > 0:
                        quota = [min(c, 21) for c in counts]
                        counts = [c - k for c, k in zip(counts, quota, strict=True)]
                        chunks.append(batches.pool(t, w, hidden, edit, rng, quota)(edit))
                    examples = np.concatenate(chunks)
                    train.append(
                        np.column_stack(
                            (np.full(n, len(banks) - 1), np.full(n, int(edit)), examples)
                        )
                    )
            else:
                counts = [4, 4, 4]
                both = batches.pool(t, w, hidden, False, rng, counts)
                other = batches.pool(t, aux, hidden, False, rng, counts)(False)
                dev.append(np.stack((both(False), both(True), other)))
    rows = np.concatenate(train)
    np.random.default_rng([seed, 112]).shuffle(rows)
    t.fs.check(len(rows) == (256 if smoke else 160000), "training size")
    t.fs.check(len(np.unique(rows[:, 2:4], axis=0)) == len(rows), "start reuse")
    dev = np.stack(dev)
    tq = rows[:, 2:4]
    dq = dev[:, (0, 2), :, :2].reshape(-1, 2)
    t.fs.check(len(np.unique(np.vstack((tq, dq)), axis=0)) == len(tq) + len(dq), "split")
    public = np.vstack((tq, dq)).astype(np.float32)
    t.fs.check(len(np.unique(public, axis=0)) == len(public), "float32 start reuse")
    return augment(t, np.stack(banks)), rows, dev


def main():
    smoke = sys.stdin.buffer.read()
    if smoke not in (b"smoke", b"locked-development"):
        raise ValueError("mode")
    banks, train, dev = make(smoke == b"smoke")
    buf = io.BytesIO()
    np.savez(buf, banks=banks, train=train, dev=dev)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    main()
