"""Fresh four-tick training queries for the paired prefix curriculum."""

import io
import sys

import numpy as np

from . import ig_shallow_data as batches


def make(smoke):
    from . import ig_task as t
    from .ig_curriculum import SEED, SMOKE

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
                    n = 16 if smoke else 562 + int((i + int(hidden) + int(edit)) % 2 == 0)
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
    t.fs.check(len(rows) == (256 if smoke else 288000), "training size")
    t.fs.check(len(np.unique(rows[:, 2:4], axis=0)) == len(rows), "start reuse")
    dev = np.stack(dev)
    tq = rows[:, 2:4]
    dq = dev[:, (0, 2), :, :2].reshape(-1, 2)
    t.fs.check(len(np.unique(np.vstack((tq, dq)), axis=0)) == len(tq) + len(dq), "split")
    public = np.vstack((tq, dq)).astype(np.float32)
    t.fs.check(len(np.unique(public, axis=0)) == len(public), "float32 start reuse")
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
