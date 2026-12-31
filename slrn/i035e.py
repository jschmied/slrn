"""I-035e. Extract frozen T2 generators on calibration operations only."""

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i035o as o
from slrn import orth_validation as val
from slrn.frozen_study import check
from slrn.orth_validation import T2, fp, mv

SMOKE_SEED = 891823
FORMAL_SEED = 891830
DEPTHS = (1, 16, 64)
AXES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


def fro(a):
    return np.linalg.norm(a, axis=(-2, -1))


def summary(x):
    return {
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
    }


def relative(delta, ref):
    den = float(np.linalg.norm(ref))
    return {
        "absolute": summary(fro(delta)),
        "relative_rms": float(np.linalg.norm(delta) / den) if den > 1e-12 else None,
    }


def combine(coeff, basis):
    return np.einsum("...k,kij->...ij", coeff, basis)


def project(a, basis):
    # Both Hamilton bases have squared Frobenius norm 4.
    return combine(np.einsum("...ij,kij->...k", a, basis) / 4, basis)


def split(a):
    left, right = project(a, o.E_L), project(a, o.E_R)
    check(float(fro(left + right - a).max()) < 1e-9, "so(4) decomposition")
    check(float(fro(left @ right - right @ left).max()) < 1e-9, "commuting factors")
    return left, right


def radius2(a):
    return -np.trace(a @ a, axis1=-1, axis2=-2) / 4


def simple_exp(a):
    r = np.sqrt(np.maximum(radius2(a), 0))[..., None, None]
    return np.cos(r) * np.eye(4) + np.sinc(r / np.pi) * a


def structured(a):
    left, right = split(a)
    return simple_exp(left) @ simple_exp(right)


def brackets(g):
    comm = np.stack([g[i] @ g[j] - g[j] @ g[i] for i, j, _ in AXES])
    z = g.reshape(3, 16)
    c, _, rank, sv = np.linalg.lstsq(z.T, comm.reshape(3, 16).T, rcond=1e-8)
    expected = np.stack([g[k] for _, _, k in AXES])
    return {
        "rank": int(rank),
        "singular_values": sv.tolist(),
        "constants_12_23_31": c.T.tolist() if rank == 3 else None,
        "closure": relative(comm - combine(c.T, g), comm),
        "unit_scale_error": relative(comm - expected, expected),
    }


def fit(v, a, q):
    check(len(v) == len(a) == len(q), "calibration size")
    z = a.reshape(len(a), 16)
    coef, _, rank, s = np.linalg.lstsq(v, z, rcond=None)
    check(rank == 3, "calibration rank")
    affine = np.linalg.lstsq(np.column_stack([v, np.ones(len(v))]), z, rcond=None)[0]
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    principal = vt[:3].reshape(3, 4, 4)
    total = float(sv @ sv)
    solver = o.solve_intertwiner(q, o.left_matrix(o.pre.lift_su2(v)))
    m = solver.pop("M")
    upper = np.triu(coef.reshape(3, 4, 4), 1)
    g = upper - upper.swapaxes(-1, -2)
    return {
        "G": g.tolist(),
        "packed": g[:, *np.triu_indices(4, 1)].tolist(),
        "affine": affine.reshape(4, 4, 4).tolist(),
        "op_condition": float(s[0] / s[-1]),
        "principal": principal.tolist(),
        "spectrum": sv.tolist(),
        "top3_energy": float(sv[:3] @ sv[:3] / total) if total > 1e-12 else None,
        "unique_span": bool(sv[2] - sv[3] > 1e-6 * sv[0]),
        "brackets": brackets(g),
        "principal_brackets": brackets(principal),
        "M": m.tolist(),
        "det_M": float(np.linalg.det(m)),
        "solver": solver,
    }


def action(v, m):
    return m @ o.left_matrix(o.pre.lift_su2(v)) @ m.T


def diagnostics(fitted, v, a, q):
    g, m, u = (np.array(fitted[k]) for k in ("G", "M", "principal"))
    pred = combine(v, g)
    affine = combine(np.column_stack([v, np.ones(len(v))]), np.array(fitted["affine"]))
    residual = a - combine(np.einsum("nij,kij->nk", a, u), u)
    left, right = split(a)
    aligned = m.T @ a @ m
    recovered, other = split(aligned)
    r2 = radius2(a)
    energy = float(np.sum(a * a))
    ideal = combine(v, o.E_L / 2)
    return {
        "principal_outside": relative(residual, a),
        "linear": relative(a - pred, a),
        "affine": relative(a - affine, a),
        "raw_SD_share": float(np.sum(left * left) / energy) if energy > 1e-12 else None,
        "raw_ASD_share": float(np.sum(right * right) / energy) if energy > 1e-12 else None,
        "outside_recovered_su2": relative(other, aligned),
        "inside_vs_law": relative(recovered - ideal, ideal),
        "radius": summary(np.sqrt(np.maximum(r2, 0))),
        "quadratic": relative(a @ a + r2[:, None, None] * np.eye(4), a @ a),
        "single_factor_exp": relative(simple_exp(a) - q, q),
        "structured_exp": relative(structured(a) - q, q),
        "linear_exp": relative(structured(pred) - q, q),
        "law_in_basis": relative(action(v, m) - q, q),
        "linear_coefficients_vs_law": relative(g - m @ (o.E_L / 2) @ m.T, g),
    }


def distinct(cal, *held):
    def codes(x):
        return {r.tobytes() for r in x.astype(np.float32).reshape(-1, 3)}

    fit_ops = codes(cal)
    check(all(fit_ops.isdisjoint(codes(x)) for x in held), "calibration overlap")
    for x in (cal, *held):
        val.valid(T2, x)


def scores(y, z):
    check(np.isfinite(z).all(), "nonfinite prediction")
    return {k: float(v["p95_deg"]) for k, v in o.pre.score_su2_so3(y, z).items()}


def compare(truth, native, z):
    a, b = scores(truth, native), scores(truth, z)
    gap = scores(native, z)
    zero = np.linalg.norm(z, axis=-1) < o.pre.ZERO_VEC_EPS
    prev = np.linalg.norm(native, axis=-1) < o.pre.ZERO_VEC_EPS
    ok = not (zero & ~prev).any() and all(
        b[k] - a[k] <= 0.1 and (a[k] > 10 or b[k] <= 10) and gap[k] <= 0.1 for k in b
    )
    return {
        "truth_p95": b,
        "native_gap_p95": gap,
        "max_abs": float(abs(z - native).max()),
        "zeros": int(zero.sum()),
        "within_screen": bool(ok),
    }


def rollout(model, fitted, s, x, truth):
    g, m = (np.array(fitted[k]) for k in ("G", "M"))
    state = dict.fromkeys(
        ("native", "faithful", "linear", "law_in_basis"), model.encode_init(fp(s))
    )
    rows = {}
    product = s
    for j, v in enumerate(x.swapaxes(0, 1), 1):
        a, q = o.gen(model, v)
        check(np.isfinite(a).all() and np.isfinite(q).all(), "nonfinite operator")
        prev = state["native"]
        state["native"] = model.step_state(prev, fp(v))
        check(torch.equal(mv(fp(q), prev), state["native"]), "native parity")
        model_v = fp(v).double().numpy()
        for arm, mat in (
            ("faithful", structured(a)),
            ("linear", structured(combine(model_v, g))),
            ("law_in_basis", action(model_v, m)),
        ):
            state[arm] = mv(fp(mat), state[arm])
        product = (o.left_matrix(o.pre.lift_su2(v)) @ product[..., None])[..., 0]
        if j in DEPTHS:
            z = {k: model.decode_state(h).double().numpy() for k, h in state.items()}
            native = z.pop("native")
            check(abs(product - truth[j]).max() < 1e-10, "left product")
            rows[str(j)] = {
                "native": scores(truth[j], native),
                "exact_reference": scores(truth[j], product),
                **{k: compare(truth[j], native, vv) for k, vv in z.items()},
            }
    return rows


def controls(cal, v):
    # Reflection interchanges the two ideals. A mixed generator breaks the
    # scalar-square shortcut even though its two factors still commute.
    reflection = np.diag([-1.0, 1.0, 1.0, 1.0])

    def planted(x):
        return reflection @ combine(x, o.E_L / 2) @ reflection, action(x, reflection)

    fit0 = fit(cal, *planted(cal))
    a, q = planted(v)
    diag = diagnostics(fit0, v, a, q)
    mixed = a + 0.25 * combine(v, o.E_L)
    native = torch.linalg.matrix_exp(torch.from_numpy(mixed)).numpy()
    mismatch = float(fro(simple_exp(mixed) - native).max())
    err = float(fro(structured(mixed) - native).max())
    check(err < 1e-10 and mismatch > 0.01, "mixed control")
    check(
        diag["raw_ASD_share"] > 0.999999
        and diag["outside_recovered_su2"]["relative_rms"] < 1e-8
        and diag["linear"]["relative_rms"] < 1e-8
        and fit0["brackets"]["unit_scale_error"]["relative_rms"] < 1e-8
        and diag["law_in_basis"]["relative_rms"] < 1e-8,
        "reflected control",
    )
    return {
        "mixed_structured_max": err,
        "mixed_simple_max": mismatch,
        "reflected_outside": diag["outside_recovered_su2"]["relative_rms"],
    }


@torch.no_grad()
def analyze(model, cal, v, s, x, truth):
    fit_a, fit_q = o.gen(model, cal)
    fitted = fit(fp(cal).double().numpy(), fit_a, fit_q)
    a, q = o.gen(model, v)
    diag = diagnostics(fitted, fp(v).double().numpy(), a, q)
    rows = rollout(model, fitted, s, x, truth)
    ident = fitted["solver"]
    eligible = (
        fitted["brackets"]["rank"] == 3
        and fitted["unique_span"]
        and not ident["nonidentifiable"]
        and not ident["rank_deficient"]
    )
    return {
        "fit": fitted,
        "held": diag,
        "rollout": rows,
        "identified": eligible,
        "mlp_scalars": sum(p.numel() for p in model.op_enc.parameters()),
        "compact_scalars": 18,
        "faithful_screen": all(row["faithful"]["within_screen"] for row in rows.values())
        and diag["structured_exp"]["absolute"]["max"] <= 1e-4,
        "linear_screen": eligible
        and diag["linear"]["relative_rms"] is not None
        and diag["linear"]["relative_rms"] <= 0.01
        and all(row["linear"]["within_screen"] for row in rows.values()),
    }


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, pins = val.pinned([T2])
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-035e",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    n = 16 if smoke else 512
    rng = np.random.default_rng(r["seed"])
    cal = val.draw(T2, rng, (4 * n,))
    v = val.draw(T2, rng, (n,))
    s = val.starts(T2, rng, n)
    x = val.draw(T2, rng, (n, 64))
    r.update(
        n=n, pins=pins, calibration_sha256=fs.digest(cal), held_sha256=fs.digest(v, s, x), models={}
    )
    fs.save(out, r)
    distinct(cal, v, x)
    truth = val.truth(T2, s, x)
    r["controls"] = controls(cal, v)
    for sd, model in models[T2].items():
        r["models"][str(sd)] = analyze(model, cal, v, s, x, truth)
        fs.save(out, r)
    r["complete"] = True
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["held_sha256"])
