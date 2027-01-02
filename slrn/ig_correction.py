"""IG-C. Frozen operator, independent calibration and protected editable memory."""

# isort: off
from . import reset_cpu as cpu
import time
import numpy as np

SEED = 891906
KINDS = ("exact", "imperfect", "unfamiliar")
ARMS = ("operator", "always", "confidence", "conditioned", "invariant", "selective")
MEMORY = ("matrix", "observed", "generator", "learned")


def plane(a, reflection=False):
    c, s = np.cos(a), np.sin(a)
    m = np.array([[c, s], [-s, c]])
    if reflection:
        m[1] *= -1
    return m


def fixture(seed, index, kind):
    rng = np.random.default_rng([seed, 229, index])
    angle = rng.uniform(-2.8, 2.8, 3)
    true = np.stack(
        [plane(a, kind == "unfamiliar" and (i != 0 or index >= 2000)) for i, a in enumerate(angle)]
    )
    bias = rng.uniform(-0.10, 0.10, 3) * int(kind != "exact")
    base = true @ np.array([plane(a) for a in np.broadcast_to(bias, 3)])
    # Independent support observations of the desired law with measurement noise.
    x = rng.normal(size=(3, 32, 2))
    clean = x @ true
    y = clean + rng.normal(scale=0.018, size=x.shape)
    starts = rng.normal(size=(96, 2))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    words = rng.integers(0, 2, (96, 16))
    goals = rng.normal(size=(96, 2))
    goals /= np.linalg.norm(goals, axis=1, keepdims=True)
    return true, base, x, y, starts, words, goals


def estimate(base, x, y):
    # Estimate angular mismatch in the primary output frame on public pairs.
    z = x @ base
    tang = np.stack((-z[..., 1], z[..., 0]), -1)
    per = (tang * (y - z)).sum(2)
    size = (z * z).sum(2)
    mean = per.sum(1) / size.sum(1)
    se = np.linalg.norm(per - size * mean[:, None], axis=1) / size.sum(1)
    return np.stack((mean, se), 1)


def features(info, conditioned):
    m, s = info.T
    f = [np.ones(len(m)), m, m * m, m**3]
    if conditioned:
        f.extend(
            [
                m / (1 + (s / 0.005) ** 2),
                s,
                m * s,
                m * np.minimum(abs(m) / np.maximum(3 * s, 1e-8), 1),
            ]
        )
    return np.column_stack(f)


def train(seed, n):
    obs = []
    targets = []
    for i in range(n):
        for kind in KINDS:
            true, base, x, y, *_ = fixture(seed, i, kind)
            obs.append(estimate(base, x, y))
            # Supervised development target only. Held-out fits receive no truth.
            targets.append((np.swapaxes(base, 1, 2) @ true - np.eye(2)).reshape(3, 4))
    weights = []
    for cond in (False, True):
        f = features(np.vstack(obs), cond)
        weights.append(
            np.linalg.solve(f.T @ f + 1.0e-6 * np.eye(f.shape[1]), f.T @ np.vstack(targets))
        )
    return weights


def bins(info):
    return np.searchsorted([1.0, 2.0, 4.0, 8.0], abs(info[:, 0]) / np.maximum(info[:, 1], 1e-8))


def calibrate(seed, n, weights):
    tally = np.zeros((5, 3), int)
    for i in range(1000, 1000 + n):
        for kind in KINDS:
            true, base, x, y, *_ = fixture(seed, i, kind)
            info = estimate(base, x, y)
            corrected = base @ (np.eye(2) + (features(info, False) @ weights[0]).reshape(3, 2, 2))
            raw = np.linalg.norm(base[:, 0] - true[:, 0], axis=1) <= 0.02
            fixed = np.linalg.norm(corrected[:, 0] - true[:, 0], axis=1) <= 0.02
            np.add.at(
                tally, bins(info), np.column_stack((np.ones(3, int), fixed & ~raw, raw & ~fixed))
            )
    return tally


def correct(base, info, weights, tally, arm):
    if arm == "operator":
        return base.copy()
    cond = arm == "conditioned"
    change = (features(info, cond) @ weights[int(cond)]).reshape(-1, 2, 2)
    if arm in ("confidence", "selective"):
        n, gain, harm = tally[bins(info)].T
        change[~((n >= 16) & (gain > harm) & (harm == 0))] = 0
    m = base @ (np.eye(2) + change)
    if arm in ("invariant", "selective"):
        u, _, v = np.linalg.svd(m)
        m = u @ v
        if arm == "selective":
            m = np.where((change != 0).any((1, 2))[:, None, None], m, base)
    return m


def execute(slots, start, words, goal):
    s = start.copy()
    states = []
    for a in words.T:
        s = np.einsum("ni,nij->nj", s, slots[a])
        states.append(s)
    states = np.stack(states, 1)
    stop = (states * goal[:, None]).sum(2) >= 0.9
    first = np.argmax(np.c_[stop, np.ones(len(s), bool)], axis=1) + 1
    return states, first


def assess(pred, truth):
    s, d = pred
    y, t = truth
    use = np.arange(16) < t[:, None]
    ok = ((np.linalg.norm(s - y, axis=2) <= 0.02) | ~use).all(1)
    return ok & (d == t), d == t, ok, ((abs(np.linalg.norm(s, axis=2) - 1) <= 1e-9) | ~use).all(1)


def outcomes(res, ref):
    solved, halt, state, norm = res
    return {
        k: int(mask.sum())
        for k, mask in {
            "joint": solved,
            "halt": halt,
            "path": state,
            "norm": norm,
            "rescued": solved & ~ref[0],
            "damaged": ~solved & ref[0],
            "lost_halt": ~halt & ref[1],
            "lost_state": ~state & ref[2],
            "lost_norm": ~norm & ref[3],
        }.items()
    }


def record(kind, mat, x, y):
    if kind == "matrix":
        return mat.copy()
    if kind == "observed":
        return np.column_stack((x, y))
    if kind == "generator":
        return np.array([np.arctan2(mat[0, 1], mat[0, 0]), np.sign(np.linalg.det(mat))])
    if kind == "learned":
        return np.linalg.solve(x.T @ x + 0.01 * np.eye(2), x.T @ y)
    raise ValueError("memory")


def read(kind, r):
    if kind == "generator":
        return plane(r[0], r[1] < 0)
    if kind == "observed":
        return np.linalg.lstsq(r[:, :2], r[:, 2:], rcond=None)[0]
    return r


def memory(kind, true, x, y, queries):
    start, words, goal = queries
    begin = time.process_time()
    stored = [record(kind, a, u, v) for a, u, v in zip(true, x, y, strict=True)]
    bank = stored[:2]
    backup = bank[1]

    def decode():
        return np.stack([read(kind, r) for r in bank])

    original = decode()
    acquired = time.process_time()
    bank[1] = stored[2]
    edited = decode()
    bank[1] = backup
    restored = decode()
    end = time.process_time()
    cpu.fs.check(
        np.array_equal(original[0], edited[0]) and np.array_equal(original, restored),
        "protected slot",
    )
    untouched = np.zeros_like(words)
    before = execute(original, start, untouched, goal)
    after = execute(edited, start, untouched, goal)
    cpu.fs.check(
        all(np.array_equal(u, v) for u, v in zip(before, after, strict=True)), "edit isolation"
    )
    score = []
    for m, j in ((original, 1), (edited, 2), (restored, 1)):
        score.append(int(assess(execute(m, *queries), execute(true[[0, j]], *queries))[0].sum()))
    return {
        "acquisition_s": acquired - begin,
        "edit_restore_s": end - acquired,
        "bytes": sum(r.nbytes for r in bank),
        "backup_bytes": backup.nbytes,
        "input_bytes": true.nbytes if kind in ("generator", "matrix") else x.nbytes + y.nbytes,
        "joint": score,
        "unchanged": len(start),
    }


def evaluate(data, weights, tally):
    true, base, x, y, *queries = data
    truth = execute(true, *queries)
    ref = assess(execute(base, *queries), truth)
    info = estimate(base, x, y)
    arms = {}
    for arm in ARMS:
        policy = correct(base, info, weights, tally, arm)
        sibling = correct(base[[0, 2]], info[[0, 2]], weights, tally, arm)
        cpu.fs.check(
            np.allclose(policy[0], sibling[0], rtol=0, atol=1.0e-14), "protected correction"
        )
        arms[arm] = outcomes(assess(execute(policy, *queries), truth), ref)
        arms[arm]["changed_slots"] = int(np.any(base[:2] != policy[:2], axis=(1, 2)).sum())
    return {
        "n": len(queries[0]),
        "hits": int((truth[1] <= 16).sum()),
        "arms": arms,
        "memory": {k: memory(k, true, x, y, queries) for k in MEMORY},
    }


def work(report, save):
    small = report["mode"] == "smoke"
    seed = report["seed"]
    begin = time.process_time()
    weights = train(seed, 4 if small else 128)
    tally = calibrate(seed, 4 if small else 64, weights)
    report.update(
        train_calibrate_s=time.process_time() - begin,
        policy_bytes=sum(w.nbytes for w in weights) + tally.nbytes,
        tally=tally.tolist(),
        weights=[w.tolist() for w in weights],
        parents=[],
    )
    for i in range(2 if small else 32):
        report["parents"].append(
            {k: evaluate(fixture(seed, 2000 + i, k), weights, tally) for k in KINDS}
        )
        if i % 8 == 7:
            save()
    return True


if __name__ == "__main__":
    raise SystemExit(cpu.start(__file__, "ig-c", SEED, [], 600, work))
