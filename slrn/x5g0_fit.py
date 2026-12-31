"""X5-G0 calibration-only extractors. No access to evaluator metadata or hidden probes."""

import numpy as np

RCOND = 1e-10
MAX_COND = 1e6
RESID = 1e-9
ARMS = ("A", "B", "C")


def infer(samples, arm):
    """Samples map opaque action tokens to four [x1,x2,y1,y2] observations."""
    if arm not in ARMS:
        raise ValueError("arm")
    operators = {}
    audit = {}
    for token, rows in samples.items():
        data = np.asarray(rows, dtype=float)
        if data.shape != (4, 4) or not np.isfinite(data).all():
            raise ValueError("calibration")
        x, y = data[:, :2], data[:, 2:]
        a = np.column_stack([x, np.ones(len(x))])
        s = np.linalg.svd(a, compute_uv=False)
        rank = int((s > s[0] * RCOND).sum())
        cond = float(s[0] / s[-1]) if rank == 3 else None
        row = audit[token] = {"rank": rank, "condition": cond}
        if rank < 3 or cond > MAX_COND:
            row["reason"] = "insufficient span or conditioning"
            continue
        if arm == "C":
            # A single affine grammar, including a free intercept.
            coeff = np.linalg.lstsq(a, y, rcond=RCOND)[0]
            options = {"affine": coeff}
        else:
            linear = np.linalg.lstsq(x, y, rcond=RCOND)[0]
            options = {}
            if arm == "A":
                # Privileged joint prior: a conjugated planar rotation/reflection pair.
                det = np.linalg.det(linear)
                if abs(det - 1) < RESID and abs(np.trace(linear)) < 2 - RESID:
                    options["rotation"] = linear
                if abs(det + 1) < RESID and abs(np.trace(linear)) < RESID:
                    options["reflection"] = linear
            else:
                u, _, vt = np.linalg.svd(x.T @ y)
                options["orthogonal"] = u @ vt
                options["diagonal"] = np.diag((x * y).sum(0) / (x * x).sum(0))
            options = {name: np.vstack([v, np.zeros(2)]) for name, v in options.items()}
        accepted = [(name, v) for name, v in options.items() if abs(a @ v - y).max() <= RESID]
        if not accepted:
            row["reason"] = "outside library or excessive residual"
            continue
        row["fits"] = [name for name, _ in accepted]
        operators[token] = accepted[0][1].tolist()
    if arm == "A" and len(operators) == 2:
        labels = {r["fits"][0] for r in audit.values()}
        r, f = map(np.asarray, operators.values())
        if len(labels) != 2 or abs((r[:2] @ f[:2]) @ (r[:2] @ f[:2]) - np.eye(2)).max() > RESID:
            return None, audit
    return (operators if len(operators) == 2 else None), audit
