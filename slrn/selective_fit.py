"""Training, diagnostic replays and disposable synchronized timing."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.selective import FINAL, LOADS, MAIN, PUBLIC, WARM, kinds

from .c3_fit import learning_rate, optimizer
from .c4 import PARAMS
from .c4_fit import timing
from .selective import ARMS, Selective
from .track_b_run import state, sync


def inputs(data, device, start=0, end=None):
    return [torch.as_tensor(data[k][start:end], dtype=torch.long, device=device) for k in PUBLIC]


def step(model, opt, data, law, device, profile=False):
    opt.zero_grad(set_to_none=True)
    labels = torch.as_tensor(data[law], device=device, dtype=torch.long)
    pred = model(*inputs(data, device))
    loss = F.cross_entropy(pred.flatten(0, 1), labels.flatten())
    if profile:
        sync(device)
        backward_start = perf_counter()
    loss.backward()
    if profile:
        sync(device)
        backward_s = perf_counter() - backward_start
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    if profile:
        sync(device)
        tick = perf_counter()
    opt.step()
    if profile:
        sync(device)
        return [backward_s, perf_counter() - tick]
    return torch.stack([loss.detach(), norm.detach()])


def fit(arm, law, train, plan, save, log):
    device = plan["device"]
    name = f"{arm}-{law}"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = Selective(arm, plan["seed"] + 1).to(device)
    save(name + "-initial", state(model))
    opt = optimizer(model)
    trace = []
    sync(device)
    tick = perf_counter()
    for i, batch in enumerate(train):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        trace.append(step(model, opt, batch, law, device))
        if (i + 1) % 100 == 0 or i + 1 == len(train):
            log("fit", name=name, step=i + 1, loss=trace[-1][0].item())
    sync(device)
    elapsed = perf_counter() - tick
    trace = torch.stack(trace).cpu().numpy()
    save(name + "-training", {"trace": trace})
    save(name + "-final", state(model))
    return {
        "loss": float(trace[-1, 0]),
        "fit_s": elapsed,
        "scale": model.scale,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def restore(arm, plan, weights):
    m = Selective(arm, plan["seed"] + 1)
    m.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return m.to(plan["device"]).eval().requires_grad_(False)


@torch.no_grad()
def forward(model, p, device, start, end, diag):
    x = inputs(p, device, start, end)
    if diag:
        return {"": model(*x).cpu().numpy()}
    # The scored call receives only the public stream. A separate observer
    # sees the site to snapshot the bank just after the intervention.
    scored = model(*x)
    site = torch.as_tensor(p["site"][start:end], device=device)
    aux = model.evaluate(*x, site)
    torch.testing.assert_close(scored, aux["learned"], rtol=1e-5, atol=1e-6)
    aux["learned"] = scored
    return {"." + k: v.cpu().numpy() for k, v in aux.items()}


def predict(model, panels, plan, diag=False):
    out = {}
    b = plan["batch"]
    for k, p in panels.items():
        # Keep twins in the same kernel shape even on a partial batch. Restore
        # the two aligned halves before sealing. Neither path couples rows.
        paired = (p["site"] >= 0).all()
        size = len(p["keys"])
        if paired:
            order = np.arange(size).reshape(2, -1).T.ravel()
            p = {name: p[name][order] for name in (*PUBLIC, "site")}
        chunks = [forward(model, p, plan["device"], i, i + b, diag) for i in range(0, size, b)]
        for suffix in chunks[0]:
            joined = np.concatenate([c[suffix] for c in chunks])
            if paired:
                joined = np.concatenate((joined[::2], joined[1::2]))
            out[k + suffix] = joined
    return out


def resources(arm, n, length, b):
    d = 12 if arm == "SO4x3" else 16
    return {
        "parameters": PARAMS[arm],
        "optimizer_moment_bytes": 8 * PARAMS[arm],
        "bank_bytes": 128 * d,
        "op_mac": 68 * d,
        "op_subtractions": d,
        "write_mac": 32 * d,
        "query_mac": 40 * d,
        "history_mac": 68 * length * d + 72 * n * d,
        "address_table_mac": 24 * 32 * 32,
        "tables_bytes": 4 * (24 * 32 + 16 * d + 6 * 4 * d),
        "public_index_bytes": 8 * (3 * n + 2 * length),
        "batch": b,
        "gathered_training_op_bytes": 4 * length * (32 + 4 * d),
        "write_scratch_bytes": 128 * n * d,
        "query_read_bytes": 4 * n * d,
        "logits_bytes": 32 * n,
        "op_read_delta_bytes": 8 * d,
        # Algorithmic transfer counts, allowing cache reuse across OPs.
        "op_bank_read_write_bytes": 3 * 128 * d,
        "op_address_and_operator_bytes": (32 + 4 * d) * 4,
        "indexed_control_state_bytes": n * d * 4,
        "optimizer_parameter_bytes": 4 * PARAMS[arm],
    }


def weights():
    """Exact batch multiplicities per fit, including partial evaluation batches."""
    result = Counter()
    for l in WARM:
        result[f"update-1-{l}-192"] = 100
    for n in LOADS:
        for l in MAIN:
            result[f"update-{n}-{l}-192"] = 50 if n == 1 else 100
        for l in (0, *FINAL):
            for kind in kinds(n, l):
                count = 192 if (n, l) == (1, 0) else (1024 if kind == "ordinary" else 2048)
                for start in range(0, count, 192):
                    result[f"final-{n}-{l}-{min(192, count - start)}"] += 1
        for l in (8, 32) if n == 1 else (0, 8, 32):
            for b in (192, 64):
                result[f"diag-{n}-{l}-{b}"] += 1
    return result


def probe(arm, plan, train, panels):
    device = plan["device"]
    model = Selective(arm, plan["seed"] + 1).to(device)
    opt = optimizer(model)
    updates = {(p["keys"].shape[1], p["ops"].shape[1]): p for p in train}
    results = {}
    for name in weights():
        tag, *shape = name.split("-")
        n, l, b = map(int, shape)
        if tag == "diag" and arm != "C":
            continue
        if plan["mode"] == "smoke":
            b = plan["batch"]
        p = updates[n, l] if tag == "update" else panels[f"{n}-{l}-ordinary"]
        if len(p["keys"]) < b:
            raise ValueError("short timing batch")

        def call(tag=tag, p=p, b=b):
            if tag == "update":
                return step(model, opt, p, "group", device, profile=True)
            return forward(model, p, device, 0, b, tag == "diag")

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        samples = []
        for rep in range(plan["repeats"] + 1):
            elapsed, val = timing(call, device)
            with torch.no_grad():
                prep, tables = timing(
                    lambda: (
                        model.transitions(),
                        model.addresses(),
                        model.value.tanh() / 4,
                        F.normalize(model.head, dim=-1) * 4,
                    ),
                    device,
                )
            if not all(torch.isfinite(t).all() for t in tables) or (
                tag != "update" and not all(np.isfinite(v).all() for v in val.values())
            ):
                raise ValueError("nonfinite timing")
            if rep:
                samples.append([elapsed, prep] + (val if tag == "update" else []))
        results[name] = {
            "samples": samples,
            "batch": b,
            "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        }
    return results


def project(records, plan):
    if set(records) != set(ARMS):
        raise ValueError("probe arms")
    summary = {}
    totals = Counter()
    for arm, grid in records.items():
        expected = {k: v for k, v in weights().items() if arm == "C" or not k.startswith("diag")}
        if grid.keys() != expected.keys():
            raise ValueError("incomplete timing grid")
        summary[arm] = {}
        for name, count in expected.items():
            tag, n, l, b = name.split("-")
            row = grid[name]
            batch = plan["batch"] if plan["mode"] == "smoke" else int(b)
            samples = np.array(row["samples"], dtype=float)
            peak = row["peak_bytes"]
            if (
                row["batch"] != batch
                or samples.shape != (plan["repeats"], 4 if tag == "update" else 2)
                or not np.isfinite(samples).all()
                or (samples <= 0).any()
                or (plan["device"] == "cuda" and (type(peak) != int or peak <= 0))
            ):
                raise ValueError("probe measurements")
            med = np.median(samples, axis=0)
            total = count * (2 if tag == "diag" else 4)
            totals[tag] += total * float(med[0])
            summary[arm][name] = {
                "median": med.tolist(),
                "mad": np.median(abs(samples - med), axis=0).tolist(),
                "peak_bytes": peak,
                "per_fit": count,
                "both_seeds": total,
                "resources": resources(arm, int(n), int(l), batch),
            }
    return {
        "grid": summary,
        "seconds": dict(totals),
        "total_s": sum(totals.values()),
        "fixture": plan["mode"] == "smoke",
    }
