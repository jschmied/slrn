"""Paired shallow control with a fitted nonlinear operator and learned correction."""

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
from . import ig_curriculum as curriculum
from . import ig_shallow as sh
from .ig_cells import cat, planes
from .ig_curriculum import diagnose, losses, oriented_margin
from .ig_shallow import (
    GIB,
    LIMIT,
    array_hash,
    decide,
    encode,
    evaluate,
    expired,
    inventory,
    lock_time,
    matched,
    sync,
    twin,
)

SEED = 891899
SMOKE = 891823
STAGES = (500, 1500, 3500, 5000)
VIEWS = ("identity", "hidden")


def fitted(x, coef):
    """Apply the fitted conjugated affine transformation in visible coordinates."""
    c, s, a, b, m00, m01, m10, m11, t0, t1 = coef[:, :10].unbind(1)
    u, v = x.unbind(1)
    y = c * v - s * u
    z = c * u + s * v - b * y.pow(3)
    y = y - a * z.square()
    # Bound excursions after a wrong route or poorly identified record.
    p = (z * m00 + y * m10 + t0).clamp(-2, 2)
    q = (z * m01 + y * m11 + t1).clamp(-2, 2) + a * p.square()
    p = p + b * q.pow(3)
    return torch.stack((p * c - q * s, p * s + q * c), 1).clamp(-8, 8)


def pick(values, weights):
    # Discrete read. Token loss trains the logits, without a surrogate gradient.
    return torch.where(weights[:, 1:2] > weights[:, :1], values[:, 1], values[:, 0])


def goal_margin(x, q):
    return (x * q[:, 5:7]).sum(1) - q[:, 7]


class Model(cells.Model):
    def __init__(self, name):
        super().__init__(name)
        layer = self.writer[-1]
        layer.out_features = 6
        layer.weight = torch.nn.Parameter(layer.weight[:6].detach().clone())
        layer.bias = torch.nn.Parameter(layer.bias[:6].detach().clone())
        self.no_correction = False

    def write(self, records, ids):
        # The erased twin arrives as 32 zero pairs with no fitted operator.
        learned = super().write(records[:, :, :32], ids)
        if records.size(2) == 32:
            params = records.new_zeros((*records.shape[:2], 10))
        else:
            params = records[:, :, 32:].flatten(2)[:, :, :10]
        return cat(learned[:, :, :8], params, learned[:, :, 8:])

    def forward(self, bank, q, ns):
        selected = self.select(bank, ns)
        keys, values = selected.split([8, 16], -1)
        reject = self.abstain(selected, q)
        h = self.start(q[:, :2])
        x = planes(h)
        initial = self.decode(cat(h, x))
        visible = q[:, :2]
        out, routes, stop = [], [], []
        for i in range(4):
            margin = oriented_margin(visible, q)
            features = cat(h, 8 * margin[:, None], q[:, 3:])
            logits = (keys * self.query(features)[:, None]).sum(-1) / (8**0.5)
            m = pick(values, logits)
            z = cat(h, m, q[:, 2:], x)
            direct = self.name == "direct"
            if direct:
                state, position = self.core(cat(z, self.ticks[i].expand(len(h), 4))).split(
                    [20, 2], 1
                )
                if i:
                    logits = position
                decoded = self.decode(cat(state, planes(state)))
            else:
                h = h + self.core(z) if self.name == "mlp" else self.core(h, z)
                state = h
                x = planes(h)
                decoded = self.decode(cat(h, x))
            if direct and i:
                # The direct predictor has no access to earlier predictions.
                pred = decoded
            else:
                pred = fitted(visible, m)
                if not self.no_correction:
                    pred = pred + 0.1 * decoded.tanh()
            if not direct:
                visible = pred
            out.append(pred)
            routes.append(logits)
            margin = goal_margin(pred, q)
            stop.append(
                self.stop(
                    cat(state, 8 * margin[:, None], q[:, 3:], pred, logits.softmax(1))
                ).squeeze(-1)
            )
        return initial, torch.stack(out, 1), torch.stack(routes, 1), torch.stack(stop, 1), reject


class Indexed(cells.Model):
    """Fit-only control using explicit public predicates and no learned components."""

    def __init__(self):
        torch.nn.Module.__init__(self)

    def write(self, records, ids):
        bank = records.new_zeros((*ids.shape, 24))
        if records.size(2) == 35:
            bank[:, :, 8:18] = records[:, :, 32:].flatten(2)[:, :, :10]
        return bank

    def abstain(self, selected, q):
        return torch.where((selected[:, :, 8:10] == 0).all(2).any(1), 1.0, -1.0)

    def forward(self, bank, q, ns):
        selected = self.select(bank, ns)
        x = q[:, :2]
        states, routes, stop = [], [], []
        for _ in range(4):
            positive = (x * q[:, 2:4]).sum(1) >= q[:, 4]
            token = torch.where(positive, q[:, 9], q[:, 8])
            logits = torch.stack((1 - token, token), 1)
            x = fitted(x, pick(selected[:, :, 8:], logits))
            states.append(x)
            routes.append(logits)
            stop.append(goal_margin(x, q))
        return (
            q[:, :2],
            torch.stack(states, 1),
            torch.stack(routes, 1),
            torch.stack(stop, 1),
            self.abstain(selected, q),
        )


def work(model):
    row = inventory(model)
    # Hard selection replaces the weighted value sum counted in inventory.
    for key in ("dense_macs", "query_macs"):
        row[key] -= 4 * 2 * 16
    row["state_bytes"] = 88
    return row


def fixture(smoke, device):
    raw = subprocess.run(
        [sys.executable, "-B", "-m", "slrn.ig_operator_data"],
        input=b"smoke" if smoke else b"locked-development",
        stdout=subprocess.PIPE,
        check=True,
        timeout=140,
    ).stdout
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arrays = [archive[k] for k in ("banks", "train", "dev")]
    fs.check(all(np.isfinite(a).all() for a in arrays), "nonfinite input")
    banks, train, dev = arrays
    n = 4 if smoke else 64
    fs.check(
        dev.shape == (n, 3, 12, 23) and banks.shape == (12 if smoke else 320, 2, 4, 35, 4),
        "fixture",
    )
    fs.check(
        train[:, 0].max() < len(banks) - n and len(train) == (256 if smoke else 160000), "split"
    )
    fs.check((dev[:, 0, :, :10] == dev[:, 1, :, :10]).all(), "edit query drift")
    fs.check((np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all(), "edit count")
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in arrays), fs.digest(
        *arrays
    )


def step(model, opt, data, k, stages):
    banks, train, _ = data
    rows = train[k * 32 : (k + 1) * 32]
    examples = rows[:, 2:]
    records = banks[rows[:, 0].long(), rows[:, 1].long()]
    # Alternate namespace placement independently of the task label.
    ns = torch.arange(32, device=train.device) % 2
    records = torch.where(ns[:, None, None, None].bool(), records.roll(2, 1), records)
    opt.zero_grad(set_to_none=True)
    bank = model.bank(records)
    q = examples[:, :10]
    result = model(bank, q, ns)
    cap = 1 if k < stages[0] else 2 if k < stages[1] else 4
    loss = losses(result, examples, twin(model, bank, ns, q), cap)
    curriculum.objective(loss).backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return torch.cat((loss.detach(), grad.detach().reshape(1)))


def screen(report, out, device, smoke, start):
    seed = report["seed"]
    torch.manual_seed(seed)
    report["inventory"] = {k: work(Model(k)) for k in cells.ARMS}
    matched(report["inventory"])
    data, digest = fixture(smoke, device)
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
    fs.save(out, report)
    report["setup_s"] = time.monotonic() - start
    states = {}
    first = 2 if smoke else 50
    stages = (2, 4, 6, 8) if smoke else STAGES
    steps = stages[-1]
    report["stages"] = list(stages)
    dev = data[2].cpu().numpy()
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
        projected = overhead + cold + warm + 1.25 * ((steps - 1) * per_step + 9 * ev)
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
        if name != "direct":
            model.no_correction = True
            arm["without_correction"] = evaluate(model, data, True)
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
    r = fs.start(**args, study="ig-operator", source=__file__, smoke_seed=SMOKE, formal_seed=SEED)
    files = [
        Path(__file__).with_name(k + ".py")
        for k in (
            "ig_operator_data",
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
