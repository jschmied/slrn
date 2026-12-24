"""Training, timing and common-panel replay. Projections use only the disposable run."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from data.iterations import PUBLIC

from .c3_fit import learning_rate, optimizer
from .dihedral import restricted
from .iterations import ARMS, HARD, LEARNED, PARAMS, TIED, Iteration, settings
from .track_b_run import state, sync


def inputs(data, device, rows=slice(None)):
    return tuple(torch.as_tensor(data[k][rows], device=device, dtype=torch.long) for k in PUBLIC)


def train_step(model, opt, data, device, i):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = learning_rate(i, 1250)
    if model.arm in TIED:
        groups = [(np.flatnonzero(data["k"] == k), k) for k in (0, 1, 2)]
    else:
        groups = [(slice(None), settings(model.arm, 2)[0])]
    tables = model.tables()
    losses = []
    for rows, k in groups:
        target = torch.as_tensor(data["target"][rows], device=device, dtype=torch.long)
        snap = model.prepare(*inputs(data, device, rows), tables)
        losses.append(F.cross_entropy(model.read(snap, k), target, reduction="sum"))
    loss = sum(losses) / 192
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return torch.stack((loss.detach(), norm.detach()))


def fit(arm, start, train, plan, save, log):
    device = plan["device"]
    model = Iteration(arm, start).to(device)
    save(arm + "-initial", state(model))
    opt = optimizer(model)
    trace = []
    samples = []
    sync(device)
    begin = perf_counter()
    for i, batch in enumerate(train[: plan["updates"]]):
        tick = perf_counter()
        trace.append(train_step(model, opt, batch, device, i))
        if plan["mode"] != "screen":
            sync(device)
            if i >= plan["warm"]:
                samples.append(perf_counter() - tick)
        if (i + 1) % 100 == 0 or i + 1 == plan["updates"]:
            log("fit", arm=arm, step=i + 1, loss=trace[-1][0].item())
    sync(device)
    elapsed = perf_counter() - begin
    save(arm + "-training", {"trace": torch.stack(trace).cpu().numpy()})
    save(arm + "-final", state(model))
    return {"fit_s": elapsed, "samples": samples, "loss": trace[-1][0].item()}


def restore(arm, weights, device):
    return (
        Iteration(arm, {k: torch.from_numpy(a) for k, a in weights.items()})
        .to(device)
        .eval()
        .requires_grad_(False)
    )


def config(arm, panel):
    d = int(panel.split("-")[0])
    pairs = [(str(k), k, False) for k in settings(arm, d)]
    if arm == LEARNED or (arm == "F" and d == 4):
        pairs.extend((f"forced{k}", k, True) for k in settings(arm, d))
    return pairs


@torch.no_grad()
def predict(model, panels, plan):
    arm = model.arm
    device = plan["device"]
    results = {}
    timing = {}

    def timed(fn):
        sync(device)
        tick = perf_counter()
        value = fn()
        sync(device)
        return perf_counter() - tick, value

    timing["table_s"], tables = timed(model.tables)
    if arm == LEARNED:
        # Charge a separate synchronized sample on actual mixed tangents.
        sample = panels["4-last"]
        snap = model.prepare(*inputs(sample, device, slice(0, plan["batch"])), tables)
        bank, p = snap[-2:]
        w = (p[:, None] @ bank)[:, :, 32:].reshape(-1, 4, 4)
        restricted(w)
        timing["exp_sample_s"], _ = timed(lambda: restricted(w))
    for name, panel in panels.items():
        modes = config(arm, name)
        for i in range(0, len(panel["query"]), plan["batch"]):
            elapsed, snap = timed(
                lambda panel=panel, i=i: model.prepare(
                    *inputs(panel, device, slice(i, i + plan["batch"])), tables
                )
            )
            timing["prepare_s"] = timing.get("prepare_s", 0.0) + elapsed
            for tag, k, forced in modes:
                stats = [] if arm == LEARNED and k == 8 and not forced else None
                elapsed, logits = timed(
                    lambda snap=snap, k=k, forced=forced, stats=stats: model.read(
                        snap, k, forced=forced, diagnostics=stats
                    )
                )
                timing[tag] = timing.get(tag, 0.0) + elapsed
                results.setdefault(f"{name}.{tag}", []).append(logits.cpu().numpy())
                if stats is not None:
                    results.setdefault(name + ".cursor", []).append(
                        torch.stack(stats, 1).cpu().numpy()
                    )
    return {k: np.concatenate(v) for k, v in results.items()}, timing


def resources(arm):
    params = PARAMS[arm]
    hard = arm in HARD
    learned = arm == LEARNED
    calls = {"S": 288, LEARNED: 288, "U4": 768, "U2": 384}.get(arm, 0)
    bank = 1472 if hard else {LEARNED: 6144, "G": 1152, "F": 320}[arm]
    mac = {
        str(k): 128 + k * (1632 if learned else 880) if hard or learned else 3648
        for k in settings(arm, 7)
    }
    train = calls * (1632 if learned else 880) + 192 * 128 if calls else 192 * 3648
    build = 24576 if learned else 0
    return {
        "parameters": params,
        "weight_bytes": params * 4,
        "moment_bytes": params * 8,
        "bank_or_feature_bytes": bank,
        "cursor_value_bytes": 192 if learned else 128 if hard else 0,
        "mac_per_query": mac,
        "build_mac": build,
        "forward_mac_per_train_batch": train + 192 * build,
        "train_calls_per_batch": calls,
        "exp4_per_call": 4 if learned else 0,
    }


def work_audit(arms):
    """Count the actual dense contractions on CPU, outside timing and table setup."""
    from data.iterations import streams

    from .iterations import initial

    weights_by_arm = initial(834100)
    batch = streams({"seed": 834100, "batches": 1, "count": 1})[1][0]
    result = {}
    x = inputs(batch, "cpu", slice(0, 8))
    for arm in arms:
        model = Iteration(arm, weights_by_arm[arm])
        k = 2 if arm == "F" else 4
        with torch.no_grad():
            tables = model.tables()
            snap = model.prepare(*x, tables)
            with FlopCounterMode(display=False) as counter:
                model.read(snap, k)
            counted = counter.get_total_flops()
            if arm != LEARNED and counted != 8 * 2 * 3648:
                raise ValueError(f"{arm} dense FLOPs {counted}")
        # Include the observed forward/backward contractions for one training batch.
        with FlopCounterMode(display=False) as counter:
            train_step(model, optimizer(model), batch, "cpu", 0)
        result[arm] = dict(
            resources(arm),
            read_flops_8_examples=counted,
            train_flops_observed=counter.get_total_flops(),
        )
    return result


def project(stats, elapsed, updates):
    """Use actual full disposable non-training time plus extrapolated update times."""
    if set(stats) != set(ARMS) or not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("incomplete projection")
    detail = {}
    for arm in ARMS:
        row = stats[arm]
        a = np.array(row["samples"], dtype=float)
        if a.shape != (updates - 2,) or not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError("probe samples")
        med = float(np.median(a))
        if not (a.sum() <= row["fit_s"] <= row["total_s"] <= elapsed):
            raise ValueError("probe times")
        detail[arm] = {
            "update_median": med,
            "update_mad": float(np.median(abs(a - med))),
            "fit_s": 1250 * med,
            "remaining_s": (1250 - updates) * med,
            "observed_s": row["total_s"],
        }
    if sum(v["observed_s"] for v in detail.values()) > elapsed:
        raise ValueError("overlapping timers")
    full = elapsed + sum(d["remaining_s"] for d in detail.values())
    return {
        "arms": detail,
        "full_with_f_s": full,
        "include_f": bool(full <= 120),
        "without_f_estimate_s": full - detail["F"]["observed_s"] - detail["F"]["remaining_s"],
    }
