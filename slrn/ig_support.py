"""Nested support experiment on fixed learned policies and identical public queries."""

import io
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import frozen_study as fs
from . import ig_cells as cells
from . import ig_shallow as sh
from . import ig_support_data as regression
from .ig_blind import Indexed, Model, public_goal_report, step, work
from .ig_curriculum import diagnose
from .ig_shallow import (
    GIB,
    LIMIT,
    array_hash,
    decide,
    encode,
    evaluate,
    expired,
    lock_time,
    matched,
    sync,
)

SEED = 891901
SMOKE = 891823
STAGES = (500, 1500, 3500, 5000)
VIEWS = ("identity", "hidden")


def fixture(smoke, device):
    raw = subprocess.run(
        [sys.executable, "-B", "-m", "slrn.ig_support_data"],
        input=b"smoke" if smoke else b"locked-development",
        stdout=subprocess.PIPE,
        check=True,
        timeout=140,
    ).stdout
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arrays = [archive[k] for k in ("banks", "train", "dev", "full", "n32", "n64")]
    fs.check(all(np.isfinite(a).all() for a in arrays), "nonfinite input")
    banks, train, dev, full, small, medium = arrays
    n = 4 if smoke else 64
    fs.check(
        dev.shape == (n, 3, 12, 23) and banks.shape == (12 if smoke else 320, 2, 4, 38, 4),
        "fixture",
    )
    fs.check(
        train[:, 0].max() < len(banks) - n and len(train) == (256 if smoke else 160000), "split"
    )
    fs.check((dev[:, 0, :, :10] == dev[:, 1, :, :10]).all(), "edit query drift")
    fs.check((np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all(), "edit count")
    fs.check(full.shape == (n, 2, 4, 128, 4), "raw support")
    fs.check((np.any(full[:, 0] != full[:, 1], axis=(2, 3)).sum(1) == 1).all(), "full edit count")
    for subset in (small, medium, banks[-n:]):
        fs.check(
            subset.shape == (n, 2, 4, 38, 4)
            and np.array_equal(subset[:, :, :, :32], full[:, :, :, :32]),
            "writer drift",
        )
        fs.check(
            (np.any(subset[:, 0] != subset[:, 1], axis=(2, 3)).sum(1) == 1).all(),
            "nested edit count",
        )

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    data = tuple(tensor(a) for a in arrays[:3])
    nested = {
        str(count): (tensor(subset), None, data[2]) for count, subset in ((32, small), (64, medium))
    }
    return data, nested, full, fs.digest(*arrays)


def unpacked_control(raw, dev, order=6):
    """Larger indexed control to measure the cost of coefficient quantization."""
    n, _, m, _ = dev.shape
    count = raw.shape[-2]

    def refuse(pairs):
        return (~pairs.any(axis=(-2, -1))).any(1).repeat(m)

    erased = raw[:, 0, :2].copy()
    erased[np.arange(n), dev[:, 0, 0, 8].astype(int)] = 0
    twin_refused = refuse(erased)
    scores = []
    for k in range(3):
        slots = slice(2, 4) if k == 2 else slice(0, 2)
        source = raw[:, int(k == 1), slots]
        coeff = np.stack([regression.regress(row, order) for row in source.reshape(-1, count, 4)])
        coeff = coeff.reshape(n, 2, -1, 2).repeat(m, axis=0).astype(np.float32)
        rows = dev[:, k].reshape(-1, 23)
        x = rows[:, :2]
        states = []
        routes = []
        halt = []
        for _ in range(4):
            high = (x * rows[:, 2:4]).sum(1) >= rows[:, 4]
            token = np.where(high, rows[:, 9], rows[:, 8]).astype(int)
            u, v = np.clip(x, -4, 4).T
            features = np.stack(
                [u ** (d - j) * v**j for d in range(order + 1) for j in range(d + 1)], 1
            )
            x = np.clip(np.einsum("ni,nij->nj", features, coeff[np.arange(len(x)), token]), -8, 8)
            states.append(x)
            routes.append(np.eye(2)[token])
            halt.append((x * rows[:, 5:7]).sum(1) - rows[:, 7])
        result = (
            rows[:, :2],
            np.stack(states, 1),
            np.stack(routes, 1),
            np.stack(halt, 1),
            np.where(refuse(source), 1.0, -1.0),
        )
        scores.append(sh.unpack(result, rows))
    reports = {}
    for i, view in enumerate(VIEWS):
        take = np.repeat(np.arange(n) % 2 == i, m)
        rows = [dev[:, k].reshape(-1, 23)[take] for k in (0, 1)]
        selected = [{k: v[take] for k, v in score.items()} for score in scores]
        reports[view] = sh.report_slice(*selected, *rows, twin_refused[take])
    return reports


def screen(report, out, device, smoke, start):
    seed = report["seed"]
    torch.manual_seed(seed)
    report["inventory"] = {k: work(Model(k)) for k in cells.ARMS}
    matched(report["inventory"])
    data, nested, full, digest = fixture(smoke, device)
    sync(device)
    report.update(
        data_sha256=digest,
        dev_shape=list(data[2].shape),
        dev_f32=encode(data[2].cpu().numpy()),
        dev_banks_f32=encode(data[0][-len(data[2]) :].cpu().numpy()),
        arms={},
    )
    report["dev_banks_shape"] = list(data[0][-len(data[2]) :].shape)
    report["indexed"] = evaluate(Indexed().to(device), data, True)
    dev = data[2].cpu().numpy()
    report["support_shape"] = list(full.shape)
    report["support_f32"] = encode(full)
    report["unpacked_indexed"] = unpacked_control(full, dev)
    report["degree10_indexed"] = unpacked_control(full, dev, 10)
    report["nested"] = {}
    for count, batch in nested.items():
        control = evaluate(Indexed().to(device), batch, True)
        paired = public_goal_report(control, dev)
        fs.check(all(control[k] == paired[k] for k in VIEWS), "paired control")
        report["nested"][count] = {
            "indexed": control,
            "unpacked_indexed": unpacked_control(full[:, :, :, : int(count)], dev),
            "dev_banks_f32": encode(batch[0].cpu().numpy()),
        }
    expected = public_goal_report(report["indexed"], dev)
    fs.check(all(report["indexed"][key] == expected[key] for key in VIEWS), "indexed STOP")
    fs.save(out, report)
    report["setup_s"] = time.monotonic() - start
    states = {}
    first = 2 if smoke else 50
    stages = (2, 4, 6, 8) if smoke else STAGES
    steps = stages[-1]
    report["stages"] = list(stages)
    for name in cells.ARMS:
        overhead = report["setup_s"] / len(cells.ARMS)
        lock_time(LIMIT - overhead)
        begin = time.monotonic()
        torch.manual_seed(seed)
        model = Model(name).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        sync(device)
        cold = time.monotonic() - begin
        losses = []
        t0 = time.monotonic()
        losses.append(step(model, opt, data, 0, stages))
        sync(device)
        warm = time.monotonic() - t0
        t1 = time.monotonic()
        for k in range(1, first):
            losses.append(step(model, opt, data, k, stages))
        sync(device)
        per_step = (time.monotonic() - t1) / (first - 1)
        t2 = time.monotonic()
        evaluate(model, data)
        sync(device)
        ev = time.monotonic() - t2
        projected = overhead + cold + warm + 1.25 * ((steps - 1) * per_step + 14 * ev)
        fs.check(bool(torch.isfinite(torch.stack(losses)).all()), "pilot finite")
        arm = report["arms"][name] = {
            "projected_s": projected,
            "step_s": per_step,
            "evaluation_s": ev,
            "checkpoints": [],
        }
        states[name] = (model, opt, losses)
        fs.save(out, report)
        arm["charged_s"] = overhead + time.monotonic() - begin
        signal.setitimer(signal.ITIMER_REAL, 0)
        if projected > LIMIT:
            raise TimeoutError(f"{name} projected cost")
    for name in cells.ARMS:
        model, opt, losses = states[name]
        arm = report["arms"][name]
        lock_time(LIMIT - arm["charged_s"])
        begin = time.monotonic()
        best = -1
        for k in range(first, steps + 1):
            if k > first:
                losses.append(step(model, opt, data, k - 1, stages))
            if k in stages:
                raw = evaluate(model, data, True)
                diag = diagnose(raw, dev)
                score = {v: raw[v] for v in VIEWS}
                successes = sum(score[v]["shallow"][0] for v in ("identity", "hidden"))
                arm["checkpoints"].append(
                    {"step": k, "hits": successes, "metrics": score, "first": diag}
                )
                if k in stages[-2:] and successes > best:
                    best = successes
                    chosen = {key: v.detach().clone() for key, v in model.state_dict().items()}
                    arm["selected"] = k
        trace = torch.stack(losses)
        fs.check(bool(torch.isfinite(trace).all()), "loss or gradient")
        arm["loss_trace"] = trace.cpu().tolist()
        model.load_state_dict(chosen)
        model.eval()
        arm["final"] = evaluate(model, data, True)
        chosen_metrics = next(
            c["metrics"] for c in arm["checkpoints"] if c["step"] == arm["selected"]
        )
        fs.check(
            all(arm["final"][key] == value for key, value in chosen_metrics.items()),
            "selected replay",
        )
        arm["public_goal"] = public_goal_report(arm["final"], dev)
        arm["nested"] = {}
        for count, batch in nested.items():
            smaller = evaluate(model, batch, True)
            arm["nested"][count] = {
                "final": smaller,
                "public_goal": public_goal_report(smaller, dev),
            }
        if name != "direct":
            model.no_correction = True
            arm["without_correction"] = evaluate(model, data, True)
            arm["without_correction_public_goal"] = public_goal_report(
                arm["without_correction"], dev
            )
            for count, batch in nested.items():
                off = evaluate(model, batch, True)
                arm["nested"][count].update(
                    without_correction=off,
                    without_correction_public_goal=public_goal_report(off, dev),
                )
            model.no_correction = False
        arm["weights_sha256"] = array_hash(model)
        arm["state"] = {key: encode(v.cpu().numpy()) for key, v in chosen.items()}
        duration = time.monotonic() - begin
        arm["charged_s"] += duration
        arm["peak_bytes"] = torch.cuda.max_memory_reserved() if device.type == "cuda" else None
        fs.save(out, report)
        arm["charged_s"] += time.monotonic() - begin - duration
        signal.setitimer(signal.ITIMER_REAL, 0)
        if arm["charged_s"] > LIMIT:
            raise TimeoutError("total cost")
    if not smoke:
        report["decision"] = decide(report["arms"])


def main():
    start = time.monotonic()
    args = fs.args()
    smoke = args["smoke"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu" if smoke else "cuda:0")
    if not smoke:
        fs.check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one dispatched GPU")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 16 * GIB / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    out = args["out"]
    r = fs.start(**args, study="ig-support", source=__file__, smoke_seed=SMOKE, formal_seed=SEED)
    files = [
        Path(__file__).with_name(k + ".py")
        for k in (
            "ig_support_data",
            "ig_blind",
            "ig_blind_data",
            "ig_curriculum",
            "ig_shallow_data",
            "ig_task",
            "reset_joint",
            "reset_cpu",
            "reset_ladder",
            "reset_maps",
        )
    ]
    r.update(
        outcome="INCOMPLETE",
        device="cpu" if smoke else torch.cuda.get_device_name(0),
        pins={Path(p).name: fs.sha(p) for p in [cells.__file__, sh.__file__, *files]},
    )
    signal.signal(signal.SIGALRM, expired)
    try:
        lock_time(LIMIT)
        screen(r, out, device, smoke, start)
        if time.monotonic() - start > len(cells.ARMS) * LIMIT:
            raise TimeoutError("outer cost")
        r.update(complete=True, outcome="SMOKE" if smoke else "DIAGNOSTIC")
    except (TimeoutError, subprocess.TimeoutExpired, torch.cuda.OutOfMemoryError) as exc:
        r["reason"] = str(exc)
    except Exception as exc:
        r.update(reason=str(exc), outcome="INVALID")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if not r["complete"]:
            r.pop("decision", None)
        r["wall_s"] = time.monotonic() - start
        fs.save(out, r)
    return 0 if r["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
