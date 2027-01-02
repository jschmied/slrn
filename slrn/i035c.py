"""I-035c frozen T1 trajectories. See docs/exp-i035c.md."""

from copy import copy

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i035o as o
from slrn import orth_validation as val
from slrn.frozen_study import check
from slrn.orth_validation import T1, fp, mv

SMOKE_SEED = 891823
FORMAL_SEED = 891829
SUMMARY = (0, 1, 4, 16, 32, 64)
WINDOWS = (1, 2, 4, 8, 16, 32)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def stats(x):
    return {"median": float(np.median(x)), "p95": float(np.quantile(x, 0.95))}


def plane(model, t, s):
    _, q = o.gen(model, t)
    r = o.rot2(2 * np.pi * t[:, 0])
    n = len(t) // 2
    sol = o.solve_intertwiner(q[:n], r[:n])
    m = sol.pop("M")
    p = m @ m.T
    q, r = q[n:], r[n:]
    off = np.eye(8) - p
    states = o.states(model, s[:n], t[n:, None, :]).reshape(-1, 8)
    cen = states - states.mean(0)
    w = model.dec.weight.detach().double().numpy().T
    den = float(((cen @ w) ** 2).sum())
    e = 1 - float(((cen @ off @ w) ** 2).sum()) / den if den > 1e-12 else None
    local = m.T @ q @ m
    sv = np.linalg.svd(local, compute_uv=False)
    phase = phase_error(local, r)
    residual = stats(o.resid(q, r, m, np.sqrt(2)))
    bad = bool(sv.min() < 1e-6 or (np.linalg.det(local) <= 0).any())
    reliable = not (
        bad
        or sol["rank_deficient"]
        or sol["nonidentifiable"]
        or e is None
        or e < 0.95
        or residual["p95"] > 0.05
    )
    return m, {
        "solver": sol,
        "M": m.tolist(),
        "E": e,
        "denominator": den,
        "residual": residual,
        "leakage": stats(np.linalg.norm(off @ q @ m, axis=(1, 2)) / np.sqrt(2)),
        "turns": t[n:, 0].tolist(),
        "phase_error_deg": phase.tolist(),
        "singular_values": sv.tolist(),
        "ill_conditioned": bad,
        "reliable": reliable,
    }


def phase_error(local, r):
    a = local @ r.swapaxes(-1, -2)
    return np.degrees(np.arctan2(a[..., 1, 0] - a[..., 0, 1], a[..., 0, 0] + a[..., 1, 1]))


def controls(x, y):
    # Embedded plane and a second plane with the same action for the mixing control.
    h = np.pad(y[0], ((0, 0), (0, 6)))
    exact, bias, mix = h, h, h
    c, s = np.cos(0.01), np.sin(0.01)
    err = np.zeros(3)
    for j, t in enumerate(x.swapaxes(0, 1), 1):
        angle = 2 * np.pi * t[:, 0]
        r = o.rot2(angle)
        q = np.broadcast_to(np.eye(8), (len(t), 8, 8)).copy()
        q[:, :2, :2] = q[:, 2:4, 2:4] = r
        exact = (q @ exact[..., None])[..., 0]
        mix = (q @ mix[..., None])[..., 0]
        a, b = mix[:, :2].copy(), mix[:, 2:4].copy()
        mix[:, :2], mix[:, 2:4] = c * a - s * b, s * a + c * b
        q[:, :2, :2] = o.rot2(angle + np.deg2rad(0.1))
        bias = (q @ bias[..., None])[..., 0]
        err = np.maximum(
            err,
            [
                norm(exact[:, :2] - y[j]).max(),
                abs(val.signed(bias[:, :2], y[j]) - 0.1 * j).max(),
                abs(norm(mix[:, 2:]) - np.sin(0.01 * j)).max(),
            ],
        )
    check(err.max() < 1e-9, "planted signature")
    return err.tolist()


def contrast(a, b, idx):
    def p(x):
        return np.quantile(x, 0.95, axis=-1)

    gain = float(p(a) - p(b))
    ci = np.quantile(p(a[idx]) - p(b[idx]), [0.025, 0.975])
    return {"gain": gain, "ci95": ci.tolist(), "material": bool(gain >= 2 and ci[0] > 0)}


def record(model, h, target):
    y = model.decode_state(h).double().numpy()
    check(np.isfinite(y).all(), "nonfinite decode")
    zero = norm(y) < o.pre.ZERO_VEC_EPS
    signed = val.signed(y, target)
    err = np.where(zero, 180.0, abs(signed))
    return (
        {
            "abs_deg": stats(err),
            "signed_median": float(np.median(signed[~zero])) if (~zero).any() else None,
            "zero": int(zero.sum()),
            "latent": stats(norm(h.double().numpy())),
            "decoded": stats(norm(y)),
            "min_decoded": float(norm(y).min()),
        },
        err,
        y,
    )


def mv64(q, h):
    return (q @ h[..., None])[..., 0]


def accounting(q, prev, h, ei, ej, acc, w):
    local = mv64(q, ei) - ej
    rho = h - mv64(q, prev)
    out = {}
    for name, value in (("local", local), ("numeric", rho)):
        total, budget = acc[name]
        total = mv64(q, total) + value
        budget = budget + norm(value)
        acc[name] = total, budget
        out[name] = {
            "step": stats(norm(value)),
            "sum_norms": stats(budget),
            "norm_sum": stats(norm(total)),
            "decoded": stats(norm(total @ w)),
        }
    combined = acc["local"][0] + acc["numeric"][0]
    gap = combined - (h - ej)
    out["closure"] = float(abs(gap).max())
    out["decoded_gap"] = float(abs(gap @ w).max())
    check(max(out["closure"], out["decoded_gap"]) < 1e-8, "accounting closure")
    return out


def trajectory(model, x, y, qs, m, shadow):
    model = copy(model)
    if shadow:
        model.state_bits = 32
    p = fp(m @ m.T)
    off = torch.eye(8) - p
    encoded = [model.encode_init(fp(s)) for s in y]
    w = model.dec.weight.double().numpy().T
    h = encoded[0]
    active = {"full": h}
    if shadow:
        active.update(sham=h, init=h @ p, project=h @ p, ideal=h @ p)
    acc = {k: (np.zeros(h.shape), np.zeros(len(h))) for k in ("local", "numeric")}
    errors, rows = {}, []
    suffix = {}
    phase_sum = np.zeros(len(h))
    for j, target in enumerate(y):
        row = {}
        if j:
            q = qs[j - 1]
            prev = h
            h = model._cast_state(mv(q, h))
            check(torch.equal(h, model.step_state(prev, fp(x[:, j - 1]))), "native state parity")
            active["full"] = h
            suffix = {
                k + 1: model._cast_state(mv(q, a))
                for k, a in {0: encoded[j - 1], **suffix}.items()
                if k < max(WINDOWS)
            }
            for k in WINDOWS:
                if k <= j:
                    active["restart" if k == 1 else f"w{k}"] = suffix[k]
                    if k == j:
                        check(torch.equal(h, suffix[k]), "window parity")
            q64 = q.double().numpy()
            row["account"] = accounting(
                q64,
                prev.double().numpy(),
                h.double().numpy(),
                encoded[j - 1].double().numpy(),
                encoded[j].double().numpy(),
                acc,
                w,
            )
            if shadow:
                r = o.rot2(2 * np.pi * x[:, j - 1, 0])
                phase_sum += phase_error(m.T @ q64 @ m, r)
                row["phase_sum_deg"] = stats(phase_sum)
                row["flux_in"] = stats(norm((mv(q, prev @ off) @ p).numpy()))
                row["flux_out"] = stats(norm((mv(q, prev @ p) @ off).numpy()))
                active["sham"] = mv(q, active["sham"]) @ (p + off)
                active["init"] = mv(q, active["init"])
                active["project"] = mv(q, active["project"]) @ p
                active["ideal"] = mv(fp(m @ r @ m.T), active["ideal"])
        active["reconstruction"] = encoded[j]
        for name, state in active.items():
            result, err, z = record(model, state, target)
            if shadow:
                result["off_plane"] = stats(norm((state @ off).numpy()))
            if name == "full":
                ref = z
            if name == "sham":
                check(abs(z - ref).max() < 1e-5, "sham parity")
            if not j:
                result["d0_shift"] = stats(norm((state - encoded[0]).numpy()))
            row[name] = result
            errors[name] = err
        rows.append(row)
    return rows, errors


@torch.no_grad()
def analyze(model, x, y, t, idx):
    m, fit = plane(model, t, y[0])
    qs = [fp(o.gen(model, a)[1]) for a in x.swapaxes(0, 1)]
    report = {"plane": fit, "d64": {}}
    last = {}
    for mode in ("native", "shadow"):
        rows, errs = trajectory(model, x, y, qs, m, mode == "shadow")
        report[mode] = rows
        last[mode] = errs
        for name, value in errs.items():
            if name != "full":
                report["d64"][mode + "_full_vs_" + name] = contrast(errs["full"], value, idx)
    for a, b in (("init", "project"), ("project", "ideal")):
        report["d64"][a + "_vs_" + b] = contrast(last["shadow"][a], last["shadow"][b], idx)
    report["d64"]["precision"] = contrast(last["native"]["full"], last["shadow"]["full"], idx)
    report["summary"] = {
        str(j): {k: report[k][j]["full"]["abs_deg"] for k in last} for j in SUMMARY
    }
    return report


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, pins = val.pinned([T1])
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-035c",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    n = 16 if smoke else 512
    rng = np.random.default_rng(r["seed"])
    s = val.starts(T1, rng, n)
    x = val.draw(T1, rng, (n, 64))
    t = val.draw(T1, rng, (n,))
    y = val.truth(T1, s, x)
    r.update(n=n, pins=pins, panel_sha256=fs.digest(s, x, t), models={})
    fs.save(out, r)
    r["controls"] = controls(x, y)
    idx = rng.integers(n, size=(32 if smoke else 2000, n))
    for sd, model in models[T1].items():
        r["models"][str(sd)] = analyze(model, x, y, t, idx)
        fs.save(out, r)
    r["complete"] = True
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["panel_sha256"])
