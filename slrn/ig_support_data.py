"""Nested public support for the blind sample-size check."""

import io
import sys

import numpy as np

from . import ig_shallow_data as batches

SIZES = (32, 64, 128)


def regress(row, order=6):
    """Generic total-degree regression on one slot's visible pairs only."""
    row = np.asarray(row, dtype=np.float32).astype(np.float64)
    if (
        row.shape not in [(n, 4) for n in SIZES]
        or not np.isfinite(row).all()
        or order not in (6, 10)
        or (order == 10 and len(row) != 128)
    ):
        raise ValueError("support")
    x, y = row[:, :2].T
    # Fix degree six for all bank fits. Degree ten is an unpacked control only.
    degree = np.repeat(np.arange(order + 1), np.arange(1, order + 2))
    basis = np.stack([x ** (k - j) * y**j for k in range(order + 1) for j in range(k + 1)], 1)
    penalty = np.diag(np.where(degree < 2, 0.0, 1.0e-5 * degree**2))
    coeff = np.linalg.lstsq(
        np.vstack([basis, penalty]),
        np.vstack([row[:, 2:], np.zeros((len(degree), 2))]),
        rcond=1e-12,
    )[0]
    return coeff


def fit_record(row):
    coeff = regress(row)
    if not np.any(row):
        return np.zeros((6, 4))
    degree = np.repeat(np.arange(7), np.arange(1, 8))
    # One quarter-octave scale per degree and one signed byte per coefficient.
    peak = np.array([np.abs(coeff[degree == d]).max() for d in range(7)])
    code = np.ceil(4 * np.log2(np.maximum(peak, 2.0**-32))).astype(np.int64) + 128
    if np.any(code > 255):
        raise ValueError("coefficient range")
    scale = np.exp2((code - 128) / 4.0) / 127.0
    quantized = np.rint(coeff / scale[degree, None]).astype(np.int64)
    if np.abs(quantized).max() > 127:
        raise ValueError("coefficient overflow")
    digits = np.r_[quantized.ravel() + 128, code]
    # Three bytes per exactly representable float32 integer. Last three
    # transport positions are replaced by learned support features in memory.
    packed = digits.reshape(21, 3) @ np.array([1, 256, 65536])
    return np.r_[packed, 0, 0, 0].reshape(6, 4)


def augment(banks):
    fits = np.empty((*banks.shape[:3], 6, 4))
    for i, bank in enumerate(banks):
        for slot in range(4):
            fits[i, 0, slot] = fit_record(bank[0, slot])
            if np.array_equal(bank[0, slot], bank[1, slot]):
                fits[i, 1, slot] = fits[i, 0, slot]
            else:
                fits[i, 1, slot] = fit_record(bank[1, slot])
    return np.concatenate([banks[:, :, :, :32], fits], axis=3)


def make(smoke):
    from . import ig_task as t
    from .ig_support import SEED, SMOKE

    # The generator is isolated. Never generate a long label in this stage.
    t.CAP = 4
    seed = SMOKE if smoke else SEED
    n_train, n_dev = (4, 2) if smoke else (128, 32)
    banks = []
    train = []
    dev = []
    for i in range(n_train + n_dev):
        w, aux = [t.system(seed, 2 * i + j) for j in (0, 1)]
        for j, world in enumerate((w, aux)):
            # An independent stream leaves system, query and first 32 pairs unchanged.
            rng_extra = np.random.default_rng([seed, 113, i, j])
            extra = t.points(rng_extra, 3 * 96, 1.5).reshape(3, 96, 2)
            world["x"] = np.concatenate((world["x"], extra), axis=1)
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
    return np.stack(banks).astype(np.float32), rows, dev


def main():
    smoke = sys.stdin.buffer.read()
    if smoke not in (b"smoke", b"locked-development"):
        raise ValueError("mode")
    banks, train, dev = make(smoke == b"smoke")
    buf = io.BytesIO()
    full = banks[-len(dev) :]
    nested = {f"n{n}": augment(full[:, :, :, :n]) for n in SIZES[:-1]}
    np.savez(buf, banks=augment(banks), train=train, dev=dev, full=full, **nested)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    main()
