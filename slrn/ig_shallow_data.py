"""Four-step development batches. Keep the CPU task generator in a child
because its process-wide CPU policy hides CUDA. Only public support, queries
and prefix labels leave this process.
"""

import io
import sys

import numpy as np


def pool(t, w, hidden, edit, rng, counts):
    # Draw in groups per system, then shuffle among systems, with no reuse.
    bins = [[] for _ in counts]
    for _ in range(32):
        n = 1024
        s = t.points(rng, n, 1.0)
        a, b = rng.uniform(-np.pi, np.pi, (2, n))
        lines = np.column_stack(
            (
                np.cos(a),
                np.sin(a),
                rng.uniform(-0.6, 0.6, n),
                np.cos(b),
                np.sin(b),
                rng.uniform(-0.6, 0.6, n),
            )
        )
        keep = (t.view(w, hidden).render(s) * lines[:, 3:5]).sum(1) < lines[:, 5]
        s, lines = s[keep], lines[keep]
        truth = t.simulate(w, hidden, s, lines, edit, verify=False)
        strata = np.searchsorted([2, 4, 5], truth["depth"])
        for i, num in enumerate(counts):
            bins[i].extend(
                (s[k], lines[k]) for k in np.flatnonzero(strata == i)[: num - len(bins[i])]
            )
        if all(len(x) == num for x, num in zip(bins, counts, strict=True)):
            break
    rows = [r for group in bins for r in group]
    t.fs.check(len(rows) == sum(counts), "shallow quota")
    rng.shuffle(rows)
    start, lines = map(np.stack, zip(*rows, strict=True))

    def public(edited):
        truth = t.simulate(w, hidden, start, lines, edited)
        q = np.column_stack((truth["states"][:, 0], lines, np.tile(w["perm"], (len(lines), 1))))
        return np.column_stack(
            (q, truth["states"][:, 1:].reshape(len(q), 8), truth["actions"], truth["depth"])
        )

    return public


def make(smoke):
    from . import ig_task as t
    from .ig_shallow import SEED, SMOKE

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
                    n = 8 if smoke else 62 + int((i + int(hidden) + int(edit)) % 2 == 0)
                    counts = [n // 3] * 3
                    for k in range(n % 3):
                        counts[(i + int(hidden) + int(edit) + k) % 3] += 1
                    examples = pool(t, w, hidden, edit, rng, counts)(edit)
                    train.append(
                        np.column_stack(
                            (np.full(n, len(banks) - 1), np.full(n, int(edit)), examples)
                        )
                    )
            else:
                counts = [4, 4, 4]
                both = pool(t, w, hidden, False, rng, counts)
                other = pool(t, aux, hidden, False, rng, counts)(False)
                dev.append(np.stack((both(False), both(True), other)))
    rows = np.concatenate(train)
    np.random.default_rng([seed, 112]).shuffle(rows)
    t.fs.check(len(rows) == (128 if smoke else 32000), "training size")
    t.fs.check(len(np.unique(rows[:, 2:4], axis=0)) == len(rows), "start reuse")
    dev = np.stack(dev)
    tq = rows[:, 2:4]
    dq = dev[:, (0, 2), :, :2].reshape(-1, 2)
    t.fs.check(len(np.unique(np.vstack((tq, dq)), axis=0)) == len(tq) + len(dq), "split")
    return np.stack(banks), rows, dev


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
