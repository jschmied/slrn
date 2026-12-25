"""M8 CPU stress runner: Protected associative memory (Protocols 1-3 + verification)."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from .m8 import (
    BoundedFifoProjector,
    alpha_write,
    delta_write,
    exact_protected_init,
    orthonormal_basis,
    p_idem_error,
    project_out_p,
    project_out_q,
    projector_from_q,
    q_ortho_error,
    replace_on_protected_write,
    storage_and_cost_table,
    stream,
    two_sided_write,
)

ROOT = Path(__file__).resolve().parents[1]
PIN_FILES = (
    "slrn/m8.py",
    "slrn/m8_run.py",
    "tests/test_m8.py",
    "docs/track-b-m8-protected.md",
    "docs/track-b-m8-run.md",
)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_pin():
    hashes = {rel: sha_file(ROOT / rel) for rel in PIN_FILES}
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), hashes


def measure_subset(m, k, v, book, codes):
    """Exact m1_stress-compatible retrieval metrics on keys k [B, n, d] -> values v [B, n, d]."""
    y = k @ m
    length = y.norm(dim=-1)
    zero = length < 1e-12
    direction = normalize(y, dim=-1, eps=1e-12).masked_fill(zero.unsqueeze(-1), 0.0)
    scores = direction @ book.mT
    target = scores.gather(2, codes.unsqueeze(-1)).squeeze(2)
    scores_other = scores.scatter(2, codes.unsqueeze(-1), -torch.inf)
    hit = (target > scores_other.amax(2) + 1e-12) & ~zero
    err = (y - v).norm(dim=-1)
    return {
        "hit": hit.double(),
        "cosine": target.double(),
        "error": err.double(),
        "zero": zero.double(),
        "norm": length.double(),
    }


def bank_spectrum(m):
    sv = torch.linalg.svdvals(m.double())
    rank = (sv > 1e-10).sum(-1)
    top = sv[:, 0]
    active_min = sv.gather(1, (rank - 1).clamp_min(0)[:, None]).squeeze(1).clamp_min(1e-30)
    cond = torch.where(rank > 0, top / active_min, torch.ones_like(top))
    return {
        "top_sv": float(top.mean().item()),
        "top_sv_max": float(top.max().item()),
        "rank": float(rank.double().mean().item()),
        "active_cond_median": float(np.median(cond.numpy())),
    }


def _simulate_protocol1_arm(keys, book, codes, size, d, arm, dtype):
    """Run one Protocol-1 arm across n = 1..4d, yielding snapshots at d/4, d/2, d, 2d, 4d."""
    b = keys.shape[0]
    k_d = keys.to(dtype=dtype)
    book_d = book.to(dtype=dtype)
    vals_d = book_d[torch.arange(b)[:, None], codes]
    m = k_d.new_zeros(b, d, d)
    tol = 1e-5 if dtype == torch.float32 else 1e-10
    vanished_total = 0
    writes_total = 0
    max_ortho_err = 0.0
    max_idem_err = 0.0

    # State for incremental arms.
    q_cols = []
    p_mat = torch.eye(d, dtype=dtype).unsqueeze(0).expand(b, -1, -1).clone()
    fifo = None
    if arm.startswith("inc_fifo_"):
        parts = arm.split("_")
        r_max = int(parts[2][1:])
        ridge = float(parts[3])
        fifo = BoundedFifoProjector(b, d, r_max, dtype=dtype)
    else:
        r_max = None
        ridge = 0.0

    checkpoints = (d // 4, d // 2, d, 2 * d, 4 * d)
    for n, (k, v) in enumerate(zip(k_d.unbind(1), vals_d.unbind(1), strict=True), 1):
        writes_total += b
        if arm == "delta_full":
            m = delta_write(m, k, v, 1.0)
        elif arm == "delta_half":
            m = delta_write(m, k, v, 0.5)
        elif arm == "two_full":
            m = two_sided_write(m, k, v, 1.0)
        elif arm == "two_half":
            m = two_sided_write(m, k, v, 0.5)
        elif arm in ("inc_q_0", "inc_q_0.01"):
            r_val = 0.0 if arm == "inc_q_0" else 0.01
            q_cur = torch.stack(q_cols, dim=-1) if q_cols else k_d.new_zeros(b, d, 0)
            k_perp = project_out_q(k, q_cur)
            m, van, knorm = alpha_write(m, k, v, k_perp, s=1.0, ridge=r_val, tol=tol)
            vanished_total += int(van.sum().item())
            if len(q_cols) < d:
                q_new = torch.where(
                    van[:, None], torch.zeros_like(k_perp), k_perp / knorm.clamp_min(1e-30)[:, None]
                )
                q_cols.append(q_new)
                max_ortho_err = max(max_ortho_err, q_ortho_error(torch.stack(q_cols, dim=-1)))
        elif arm == "inc_p_0":
            k_perp = project_out_p(k, p_mat)
            m, van, knorm = alpha_write(m, k, v, k_perp, s=1.0, ridge=0.0, tol=tol)
            vanished_total += int(van.sum().item())
            q_new = torch.where(
                van[:, None], torch.zeros_like(k_perp), k_perp / knorm.clamp_min(1e-30)[:, None]
            )
            p_mat = p_mat - q_new.unsqueeze(2) * q_new.unsqueeze(1)
            max_idem_err = max(max_idem_err, p_idem_error(p_mat))
        elif fifo is not None:
            m, van, _ = fifo.write(m, k, v, s=1.0, ridge=ridge, tol=tol)
            vanished_total += int(van.sum().item())
            max_ortho_err = max(max_ortho_err, fifo.last_ortho_err)
        else:
            raise ValueError(f"unknown protocol1 arm: {arm}")

        if n in checkpoints:
            sub = measure_subset(m, k_d[:, :n], vals_d[:, :n], book_d[:, : size or n], codes[:, :n])
            spec = bank_spectrum(m)
            # Chronological index 0 is oldest, n-1 is newest.
            row = {
                "arm": arm,
                "dtype": "fp32" if dtype == torch.float32 else "fp64",
                "n": n,
                "acc_all": float(sub["hit"].mean().item()),
                "acc_oldest": float(sub["hit"][:, 0].mean().item()),
                "acc_newest": float(sub["hit"][:, -1].mean().item()),
                "acc_recent16": float(sub["hit"][:, max(0, n - 16) :].mean().item()),
                "acc_recent24": float(sub["hit"][:, max(0, n - 24) :].mean().item()),
                "acc_evicted16": float(sub["hit"][:, : n - 16].mean().item()) if n > 16 else None,
                "acc_evicted24": float(sub["hit"][:, : n - 24].mean().item()) if n > 24 else None,
                "err_all": float(sub["error"].mean().item()),
                "cos_all": float(sub["cosine"].mean().item()),
                "vanish_rate": float(vanished_total / writes_total),
                "max_q_ortho_err": max_ortho_err if (arm.startswith("inc_q") or fifo is not None) else None,
                "max_p_idem_err": max_idem_err if arm == "inc_p_0" else None,
                **spec,
            }
            yield row


def run_protocol1(seed, trials, d, *, smoke=False):
    """Protocol 1: Full m1_stress grid comparing delta, two, inc_proj (Q/P), and bounded FIFO."""
    rhos = (None, 0.9) if smoke else (None, 0.0, 0.3, 0.6, 0.9)
    sizes = (4, 0) if smoke else (1, 2, 4, 16, 0)
    r_half, r_3q = d // 2, 3 * d // 4
    arms = (
        "delta_full",
        "delta_half",
        "two_full",
        "two_half",
        "inc_q_0",
        "inc_q_0.01",
        "inc_p_0",
        f"inc_fifo_r{r_half}_0",
        f"inc_fifo_r{r_half}_0.01",
        f"inc_fifo_r{r_3q}_0",
        f"inc_fifo_r{r_3q}_0.01",
    )
    rows = []
    for rho in rhos:
        for size in sizes:
            keys, book, codes = stream(seed, trials, d, rho, size, dtype=torch.float64)
            # Run FP64 on all (rho, size); run FP32 cross-check on key correlation levels.
            dtypes = (torch.float64, torch.float32) if rho in (None, 0.9) else (torch.float64,)
            for dtype in dtypes:
                for arm in arms:
                    for row in _simulate_protocol1_arm(keys, book, codes, size, d, arm, dtype):
                        rows.append({"rho": rho, "size": size, **row})
    return rows


def run_protocol2(seed, trials, d, *, smoke=False):
    """Protocol 2: AlphaEdit protected-vs-mutable partition across r = 0..d and m mutable writes."""
    rhos = (None, 0.9) if smoke else (None, 0.3, 0.9)
    sizes = (4, 0) if smoke else (4, 0)
    rs = (0, d // 2, d - 1, d) if smoke else (0, d // 4, d // 2, 3 * d // 4, d - 1, d)
    m_loads = (d // 2, d) if smoke else (d // 4, d // 2, d, 2 * d)
    max_m = max(m_loads)
    arms = (
        "delta_full",
        "two_full",
        "alpha_q_0",
        "alpha_p_0",
        "alpha_q_0.01",
        "alpha_q_0.1",
    )
    rows = []
    for rho in rhos:
        for size in sizes:
            keys, book, codes = stream(
                seed + 101, trials, d, rho, size, n_keys=d + max_m, dtype=torch.float64
            )
            dtypes = (torch.float64, torch.float32) if rho in (None, 0.9) else (torch.float64,)
            for dtype in dtypes:
                k_d = keys.to(dtype=dtype)
                book_d = book.to(dtype=dtype)
                vals_d = book_d[torch.arange(trials)[:, None], codes]
                tol = 1e-5 if dtype == torch.float32 else 1e-10
                for r in rs:
                    k_prot, v_prot, c_prot = k_d[:, :r], vals_d[:, :r], codes[:, :r]
                    k_mut, v_mut, c_mut = k_d[:, r : r + max_m], vals_d[:, r : r + max_m], codes[:, r : r + max_m]
                    m_init, q_prot = exact_protected_init(k_prot, v_prot, ridge=0.0)
                    p_prot = projector_from_q(q_prot)
                    q_err = q_ortho_error(q_prot)
                    p_err = p_idem_error(p_prot)
                    for arm in arms:
                        m = m_init.clone()
                        van_sum = 0
                        w_sum = 0
                        for step_i in range(1, max_m + 1):
                            k = k_mut[:, step_i - 1]
                            v = v_mut[:, step_i - 1]
                            w_sum += trials
                            if arm == "delta_full":
                                m = delta_write(m, k, v, 1.0)
                            elif arm == "two_full":
                                m = two_sided_write(m, k, v, 1.0)
                            elif arm == "alpha_q_0":
                                kp = project_out_q(k, q_prot)
                                m, van, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.0, tol=tol)
                                van_sum += int(van.sum().item())
                            elif arm == "alpha_p_0":
                                kp = project_out_p(k, p_prot)
                                m, van, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.0, tol=tol)
                                van_sum += int(van.sum().item())
                            elif arm == "alpha_q_0.01":
                                kp = project_out_q(k, q_prot)
                                m, van, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.01, tol=tol)
                                van_sum += int(van.sum().item())
                            elif arm == "alpha_q_0.1":
                                kp = project_out_q(k, q_prot)
                                m, van, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.1, tol=tol)
                                van_sum += int(van.sum().item())

                            if step_i in m_loads:
                                vocab = book_d[:, : size or (r + step_i)]
                                mut_sub = measure_subset(
                                    m, k_mut[:, :step_i], v_mut[:, :step_i], vocab, c_mut[:, :step_i]
                                )
                                if r > 0:
                                    prot_sub = measure_subset(m, k_prot, v_prot, vocab, c_prot)
                                    prot_acc = float(prot_sub["hit"].mean().item())
                                    prot_err = float(prot_sub["error"].mean().item())
                                else:
                                    prot_acc = None
                                    prot_err = None
                                spec = bank_spectrum(m)
                                rows.append(
                                    {
                                        "rho": rho,
                                        "size": size,
                                        "dtype": "fp32" if dtype == torch.float32 else "fp64",
                                        "r": r,
                                        "m_writes": step_i,
                                        "arm": arm,
                                        "prot_acc": prot_acc,
                                        "prot_err": prot_err,
                                        "mut_acc": float(mut_sub["hit"].mean().item()),
                                        "mut_err": float(mut_sub["error"].mean().item()),
                                        "vanish_rate": float(van_sum / w_sum),
                                        "q_ortho_err": q_err if "q" in arm else None,
                                        "p_idem_err": p_err if "p" in arm else None,
                                        **spec,
                                    }
                                )
    return rows


def run_protocol3(seed, trials, d, *, smoke=False):
    """Protocol 3: Needed overwrites on protected vs mutable keys, incl. replace-on-protected."""
    rhos = (None, 0.9) if smoke else (None, 0.3, 0.9)
    r = d // 2
    n_over = max(2, r // 2)  # overwrite first half of protected keys; keep second half untouched
    n_mut = max(2, r // 2)
    arms = (
        "delta_full",
        "two_full",
        "alpha_static_0",
        "alpha_static_0.01",
        "alpha_replace_0",
        "alpha_replace_0.01",
        "alpha_replace_0.1",
    )
    rows = []
    for rho in rhos:
        # Continuous distinct codebook so old vs new values are strictly distinct.
        n_tot = r + n_mut + n_over + n_mut
        keys, book, _ = stream(seed + 202, trials, d, rho, 0, n_keys=n_tot, dtype=torch.float64)
        # Code indices: 0..r-1 initial protected values; r..r+n_mut-1 initial mutable values;
        # next n_over = new values for overwritten protected keys; next n_mut = new mutable values.
        c_prot_old = torch.arange(0, r).expand(trials, -1)
        c_mut_old = torch.arange(r, r + n_mut).expand(trials, -1)
        c_prot_new = torch.arange(r + n_mut, r + n_mut + n_over).expand(trials, -1)
        c_mut_new = torch.arange(r + n_mut + n_over, n_tot).expand(trials, -1)

        k_prot = keys[:, :r]
        k_mut = keys[:, r : r + n_mut]
        v_prot_old = book[:, :r]
        v_mut_old = book[:, r : r + n_mut]
        v_prot_new = book[:, r + n_mut : r + n_mut + n_over]
        v_mut_new = book[:, r + n_mut + n_over : n_tot]

        # Initialize bank cleanly with all r protected + n_mut mutable facts.
        m_init, _ = exact_protected_init(
            torch.cat([k_prot, k_mut], dim=1), torch.cat([v_prot_old, v_mut_old], dim=1), ridge=0.0
        )
        q_prot = orthonormal_basis(k_prot)

        for target_kind in ("protected_overwrite", "mutable_overwrite"):
            for arm in arms:
                m = m_init.clone()
                if target_kind == "protected_overwrite":
                    for idx in range(n_over):
                        k = k_prot[:, idx]
                        v = v_prot_new[:, idx]
                        if arm == "delta_full":
                            m = delta_write(m, k, v, 1.0)
                        elif arm == "two_full":
                            m = two_sided_write(m, k, v, 1.0)
                        elif arm == "alpha_static_0":
                            kp = project_out_q(k, q_prot)
                            m, _, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.0, tol=1e-10)
                        elif arm == "alpha_static_0.01":
                            kp = project_out_q(k, q_prot)
                            m, _, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.01, tol=1e-10)
                        elif arm == "alpha_replace_0":
                            m, _, _ = replace_on_protected_write(
                                m, k_prot, idx, v, s=1.0, ridge=0.0, tol=1e-10
                            )
                        elif arm == "alpha_replace_0.01":
                            m, _, _ = replace_on_protected_write(
                                m, k_prot, idx, v, s=1.0, ridge=0.01, tol=1e-10
                            )
                        elif arm == "alpha_replace_0.1":
                            m, _, _ = replace_on_protected_write(
                                m, k_prot, idx, v, s=1.0, ridge=0.1, tol=1e-10
                            )
                    new_sub = measure_subset(m, k_prot[:, :n_over], v_prot_new, book, c_prot_new)
                    stale_sub = measure_subset(
                        m, k_prot[:, :n_over], v_prot_old[:, :n_over], book, c_prot_old[:, :n_over]
                    )
                    nbr_sub = measure_subset(
                        m, k_prot[:, n_over:], v_prot_old[:, n_over:], book, c_prot_old[:, n_over:]
                    )
                else:
                    for idx in range(n_mut):
                        k = k_mut[:, idx]
                        v = v_mut_new[:, idx]
                        if arm == "delta_full":
                            m = delta_write(m, k, v, 1.0)
                        elif arm == "two_full":
                            m = two_sided_write(m, k, v, 1.0)
                        elif arm in ("alpha_static_0", "alpha_replace_0"):
                            kp = project_out_q(k, q_prot)
                            m, _, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.0, tol=1e-10)
                        elif arm in ("alpha_static_0.01", "alpha_replace_0.01"):
                            kp = project_out_q(k, q_prot)
                            m, _, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.01, tol=1e-10)
                        elif arm == "alpha_replace_0.1":
                            kp = project_out_q(k, q_prot)
                            m, _, _ = alpha_write(m, k, v, kp, s=1.0, ridge=0.1, tol=1e-10)
                    new_sub = measure_subset(m, k_mut, v_mut_new, book, c_mut_new)
                    stale_sub = measure_subset(m, k_mut, v_mut_old, book, c_mut_old)
                    nbr_sub = measure_subset(m, k_prot, v_prot_old, book, c_prot_old)

                spec = bank_spectrum(m)
                rows.append(
                    {
                        "rho": rho,
                        "target": target_kind,
                        "arm": arm,
                        "overwrite_acc": float(new_sub["hit"].mean().item()),
                        "overwrite_err": float(new_sub["error"].mean().item()),
                        "stale_acc": float(stale_sub["hit"].mean().item()),
                        "neighbour_acc": float(nbr_sub["hit"].mean().item()),
                        "neighbour_err": float(nbr_sub["error"].mean().item()),
                        **spec,
                    }
                )
    return rows


def render_summary(plan, p1, p2, p3):
    lines = [
        f"# Track B · M8 Protected Associative Memory ({plan['mode']} · d={plan['d']} · trials={plan['trials']})",
        "",
        "## Protocol 1 Highlights (FP64, size=4 repeated & size=0 continuous, rho=None & 0.9)",
        "",
        "| rho | size | n | arm | acc_all | oldest | newest | rec16 | rec24 | top_sv | vanish |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    d = plan["d"]
    for r in p1:
        if r["dtype"] == "fp64" and r["rho"] in (None, 0.9) and r["size"] in (4, 0) and r["n"] in (d, 2 * d, 4 * d):
            lines.append(
                f"| {r['rho']} | {r['size']} | {r['n']} | {r['arm']} | {r['acc_all']:.3f} | "
                f"{r['acc_oldest']:.3f} | {r['acc_newest']:.3f} | {r['acc_recent16']:.3f} | "
                f"{r['acc_recent24']:.3f} | {r['top_sv']:.2f} | {r['vanish_rate']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Protocol 1 FP32 Projector Drift Check (rho=0.9, size=0, n=d)",
            "",
            "| arm | dtype | acc_all | top_sv | q_ortho_err | p_idem_err |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for r in p1:
        if r["rho"] == 0.9 and r["size"] == 0 and r["n"] == d and r["arm"] in ("inc_q_0", "inc_p_0", f"inc_fifo_r{d//2}_0"):
            qo = "-" if r["max_q_ortho_err"] is None else f"{r['max_q_ortho_err']:.2e}"
            pi = "-" if r["max_p_idem_err"] is None else f"{r['max_p_idem_err']:.2e}"
            lines.append(f"| {r['arm']} | {r['dtype']} | {r['acc_all']:.3f} | {r['top_sv']:.2f} | {qo} | {pi} |")

    lines.extend(
        [
            "",
            "## Protocol 2 Highlights (FP64, size=0, m_writes=d)",
            "",
            "| rho | r | arm | prot_acc | prot_err | mut_acc | top_sv | vanish |",
            "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for r in p2:
        if r["dtype"] == "fp64" and r["size"] == 0 and r["m_writes"] == d:
            pa = "-" if r["prot_acc"] is None else f"{r['prot_acc']:.3f}"
            pe = "-" if r["prot_err"] is None else f"{r['prot_err']:.2e}"
            lines.append(
                f"| {r['rho']} | {r['r']} | {r['arm']} | {pa} | {pe} | {r['mut_acc']:.3f} | "
                f"{r['top_sv']:.2f} | {r['vanish_rate']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Protocol 3: Needed Overwrites (Protected vs Mutable, Neighbour Bleed)",
            "",
            "| rho | target | arm | overwrite_acc | stale_acc | neighbour_acc | neighbour_err | top_sv |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in p3:
        lines.append(
            f"| {r['rho']} | {r['target']} | {r['arm']} | {r['overwrite_acc']:.3f} | "
            f"{r['stale_acc']:.3f} | {r['neighbour_acc']:.3f} | {r['neighbour_err']:.2e} | {r['top_sv']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def run(out_dir, *, mode="stress", seed=842701, trials=None, d=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    smoke = mode == "smoke"
    trials = (8 if smoke else 32) if trials is None else trials
    d = (16 if smoke else 32) if d is None else d
    out = Path(out_dir)
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    out.mkdir(parents=True, exist_ok=False)
    t0 = perf_counter()
    pin, pin_files = source_pin()
    plan = {
        "mode": mode,
        "seed": seed,
        "trials": trials,
        "d": d,
        "storage_and_cost": storage_and_cost_table(d),
        "source_pin": pin,
        "source_files": pin_files,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    p1 = run_protocol1(seed, trials, d, smoke=smoke)
    p2 = run_protocol2(seed, trials, d, smoke=smoke)
    p3 = run_protocol3(seed, trials, d, smoke=smoke)

    def dump(name, obj):
        (out / name).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")

    dump("plan.json", plan)
    dump("protocol1_grid.json", {"rows": p1})
    dump("protocol2_partition.json", {"rows": p2})
    dump("protocol3_overwrite.json", {"rows": p3})
    (out / "summary.md").write_text(render_summary(plan, p1, p2, p3))

    files = {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    report = {
        "mode": mode,
        "source_pin": pin,
        "counts": {"protocol1": len(p1), "protocol2": len(p2), "protocol3": len(p3)},
        "wall_s": perf_counter() - t0,
        "files": files,
    }
    dump("report.json", report)
    rep_sha = sha_file(out / "report.json")
    return rep_sha, report


def verify(out_dir, expected_sha):
    out = Path(out_dir)
    rep_path = out / "report.json"
    if sha_file(rep_path) != expected_sha:
        raise ValueError("report seal mismatch")
    report = json.loads(rep_path.read_text())
    expected_files = {
        "plan.json",
        "protocol1_grid.json",
        "protocol2_partition.json",
        "protocol3_overwrite.json",
        "summary.md",
    }
    actual_files = {p.name for p in out.iterdir() if p.is_file() and p.name != "report.json"}
    if set(report.get("files", {})) != expected_files or actual_files != expected_files:
        raise ValueError("unexpected file set")
    for fname, digest in report["files"].items():
        if sha_file(out / fname) != digest:
            raise ValueError(f"file seal mismatch: {fname}")
    plan = json.loads((out / "plan.json").read_text())
    pin, _ = source_pin()
    if report.get("source_pin") != pin or plan.get("source_pin") != pin:
        raise ValueError("source pin mismatch")
    p1 = json.loads((out / "protocol1_grid.json").read_text())["rows"]
    p2 = json.loads((out / "protocol2_partition.json").read_text())["rows"]
    p3 = json.loads((out / "protocol3_overwrite.json").read_text())["rows"]
    if (out / "summary.md").read_text() != render_summary(plan, p1, p2, p3):
        raise ValueError("summary drift")
    return {
        "seals_valid": True,
        "mode": report["mode"],
        "counts": report["counts"],
        "source_pin": pin,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    subs.add_parser("pin")
    vsub = subs.add_parser("verify")
    vsub.add_argument("--out", type=Path, required=True)
    vsub.add_argument("--report-sha256", required=True)
    for mode in ("smoke", "stress"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=842701)
    args = p.parse_args()
    if args.cmd == "pin":
        print(source_pin()[0])
    elif args.cmd == "verify":
        print(json.dumps(verify(args.out, args.report_sha256), sort_keys=True))
    else:
        rep_sha, rep = run(args.out, mode=args.cmd, seed=args.seed)
        print(json.dumps({"report_sha256": rep_sha, **rep}, sort_keys=True))


if __name__ == "__main__":
    main()
