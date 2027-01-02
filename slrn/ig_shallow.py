"""IG shallow screen. One paired draw, no depth continuation or held inputs."""

import base64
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
from . import ig_shallow_data as batches

SEED = 891897
SMOKE = 891823
LIMIT = 180
GIB = 1024**3


def fixture(smoke, device):
    raw = subprocess.run(
        [sys.executable, "-B", "-m", "slrn.ig_shallow_data"],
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
        dev.shape == (n, 3, 12, 23) and banks.shape == (12 if smoke else 320, 2, 4, 32, 4),
        "fixture",
    )
    fs.check(
        train[:, 0].max() < len(banks) - n and len(train) == (128 if smoke else 32000), "split"
    )
    fs.check((dev[:, 0, :, :10] == dev[:, 1, :, :10]).all(), "edit query drift")
    fs.check((np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all(), "edit count")
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in arrays), fs.digest(
        *arrays
    )


def count(module):
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def inventory(model):
    # Trace actual dense calls on one complete four-step query with support.
    macs = {}

    def visit(m, x, y):
        if isinstance(m, torch.nn.Linear):
            key = "linear"
            macs[key] = macs.get(key, 0) + y.numel() * m.in_features
        elif isinstance(m, torch.nn.GRUCell):
            macs["gates"] = macs.get("gates", 0) + 3 * m.hidden_size * (
                m.input_size + m.hidden_size
            )

    hooks = [m.register_forward_hook(visit) for m in model.modules()]
    try:
        dummy = torch.zeros(1, 4, 32, 4)
        bank = model.bank(dummy)
        writer = sum(macs.values())
        model(bank, torch.zeros(1, 10), torch.zeros(1, dtype=torch.long))
    finally:
        for hook in hooks:
            hook.remove()
    macs["read"] = 4 * 2 * (8 + 16)
    if model.name == "loop":
        macs["attention"] = 4 * 2 * 4 * 4 * 5
    return {
        "core": count(model.core),
        "total": count(model),
        "dense_macs": sum(macs.values()),
        "writer_macs": writer,
        "query_macs": sum(macs.values()) - writer,
        "bank_bytes": bank.numel() * bank.element_size(),
        "state_bytes": 80,
    }


def matched(rows):
    for key, ratio in [("core", 1.05), ("total", 1.05), ("dense_macs", 1.10)]:
        values = [r[key] for r in rows.values()]
        fs.check(max(values) <= ratio * min(values), key)


def twin(model, bank, ns, q):
    # Replace a token by 32 identical zero-to-zero rows as in I-061.
    zeros = bank.new_zeros(len(bank), 32, 4)
    erased = model.edit(bank, ns * 2 + q[:, 8].long(), zeros)
    return model.abstain(model.select(erased, ns), q)


def step(model, opt, data, k):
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
    loss = cells.losses(result, examples, twin(model, bank, ns, q))
    loss.sum().backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return torch.cat((loss.detach(), grad.detach().reshape(1)))


def hits(flag, mask):
    return [int((flag & mask).sum()), int(mask.sum())]


def unpack(result, examples):
    initial, state, route, halt, ref = result
    fs.check(all(np.isfinite(x).all() for x in result), "nonfinite prediction")
    depth = examples[:, 22].astype(int)
    tick = np.arange(1, 5)
    active = tick <= depth[:, None]
    pred = np.argmax(np.column_stack((halt >= 0, np.ones(len(depth), bool))), axis=1) + 1
    token = route.argmax(2)
    route_ok = ((token == examples[:, 18:22]) | ~active).all(1)
    dist = np.linalg.norm(state - examples[:, 10:18].reshape(-1, 4, 2), axis=2)
    state_ok = ((dist <= 0.02) | ~active).all(1)
    valid = ref < 0
    solved = valid & state_ok & route_ok & (pred == depth)
    return {
        "solved": solved,
        "route": route_ok,
        "state": state_ok,
        "stop": pred,
        "accepted": valid,
        "initial": np.linalg.norm(initial - examples[:, :2], axis=1) <= 0.02,
    }


def report_slice(base, edit, preserved, examples, updated, ambiguous):
    d = examples[:, 22].astype(int)
    e = updated[:, 22].astype(int)

    def endpoint(q, depth):
        return q[:, 10:18].reshape(-1, 4, 2)[np.arange(len(depth)), np.minimum(4, depth) - 1]

    changed = (d != e) | (
        (d <= 4) & (np.linalg.norm(endpoint(examples, d) - endpoint(updated, e), axis=1) > 0.02)
    )
    untouched = ((examples[:, 18:22] == examples[:, 8, None]) | (np.arange(4) >= d[:, None])).all(1)
    fs.check(not (untouched & changed).any(), "bad edit labels")
    orig = base["solved"]
    new = edit["solved"]
    return {
        "shallow": hits(orig, d <= 4),
        "bins": [hits(orig, d <= 2), hits(orig, (d > 2) & (d <= 4))],
        "censored": hits(orig, d == 5),
        "premature": hits(base["stop"] < 5, d == 5),
        "changed": hits(new, changed & (e <= 4)),
        "changed_censored": hits(new, changed & (e == 5)),
        "untouched": hits(new, untouched),
        "retained": hits(new, untouched & orig),
        "unrelated_correct": int(preserved["solved"].sum()),
        "n": len(d),
        "refused_twin": int(ambiguous.sum()),
        "diagnostics": {
            k: hits(base[k], d <= 4) for k in ("initial", "accepted", "state", "route")
        },
        "exact_stop": hits(base["stop"] == d, d <= 4),
    }


def array_hash(model):
    return fs.digest(*(v.detach().cpu().numpy() for v in model.state_dict().values()))


def encode(x):
    return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode("ascii")


@torch.no_grad()
def evaluate(model, data, archive=False):
    banks, _, dev = data
    n, _, m, _ = dev.shape
    raw = banks[-n:]
    idx = torch.arange(n, device=dev.device)
    slot = dev[:, 0, 0, 9].long()
    original = model.bank(raw[:, 0])
    changed = model.edit(original, slot, raw[idx, 1, slot])
    mask = torch.arange(4, device=dev.device)[None, :] != slot[:, None]
    fs.check(torch.equal(original[mask], changed[mask]), "collateral")
    restored = changed.clone()
    restored[idx, slot] = original[idx, slot]
    fs.check(torch.equal(restored, original), "restore")

    def run(bank, k):
        rows = dev[:, k].reshape(-1, 23)
        ns = torch.full((len(rows),), int(k == 2), device=dev.device, dtype=torch.long)
        repeated = bank.repeat_interleave(m, dim=0)
        return [x.cpu().numpy() for x in model(repeated, rows[:, :10], ns)]

    outs = [run(original, 0), run(changed, 1), run(original, 2)]
    for a, b in zip(outs[2], run(changed, 2), strict=True):
        fs.check(np.array_equal(a, b), "unrelated")
    for a, b in zip(outs[0], run(restored, 0), strict=True):
        fs.check(np.array_equal(a, b), "restore answers")
    q = dev[:, 0, :, :10].reshape(-1, 10)
    amb = twin(
        model,
        original.repeat_interleave(m, dim=0),
        torch.zeros(n * m, dtype=torch.long, device=q.device),
        q,
    )
    fs.check(bool(torch.isfinite(amb).all()), "twin")
    dataset = dev.cpu().numpy()
    reports = {}
    for i, key in enumerate(("identity", "hidden")):
        take = np.repeat(np.arange(n) % 2 == i, m)
        ex = [dataset[:, k].reshape(-1, 23)[take] for k in range(3)]
        scores = [unpack([v[take] for v in o], target) for o, target in zip(outs, ex, strict=True)]
        reports[key] = report_slice(*scores, ex[0], ex[1], amb.cpu().numpy()[take] >= 0)
    if archive:
        reports["outputs"] = [[encode(v) for v in out] for out in outs]
        reports["twin_logits"] = encode(amb.cpu().numpy())
        reports["memory"] = [fs.digest(b.cpu().numpy()) for b in (original, changed, restored)]
    return reports


def passes(m):
    def ok(pair, minimum):
        return pair[1] > 0 and 100 * pair[0] >= minimum * pair[1]

    n, d = m["premature"]
    return (
        ok(m["shallow"], 90)
        and ok(m["changed"], 80)
        and ok(m["retained"], 99)
        and d > 0
        and 100 * n <= 2 * d
    )


def decide(arms):
    fs.check(set(arms) == set(cells.ARMS), "incomplete arms")
    passed = [
        name
        for name, r in arms.items()
        if all(passes(r["final"][view]) for view in ("identity", "hidden"))
    ]
    return {"passed": passed, "disposition": "DEPTH_REVIEW" if "ig" in passed else "STOP"}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def expired(*_):
    raise TimeoutError("arm limit")


def lock_time(left):
    if left <= 0:
        raise TimeoutError("budget")
    signal.setitimer(signal.ITIMER_REAL, left)


def screen(report, out, device, smoke, start):
    seed = report["seed"]
    torch.manual_seed(seed)
    report["inventory"] = {k: inventory(cells.Model(k)) for k in cells.ARMS}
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
    report["setup_s"] = time.monotonic() - start
    fs.save(out, report)
    states = {}
    first = 2 if smoke else 50
    steps = 4 if smoke else 1000
    for name in cells.ARMS:
        overhead = report["setup_s"] / len(cells.ARMS)
        lock_time(LIMIT - overhead)
        begin = time.monotonic()
        torch.manual_seed(seed)
        model = cells.Model(name).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        sync(device)
        cold = time.monotonic() - begin
        losses = []
        t0 = time.monotonic()
        losses.append(step(model, opt, data, 0))
        sync(device)
        warm = time.monotonic() - t0
        t1 = time.monotonic()
        for k in range(1, first):
            losses.append(step(model, opt, data, k))
        sync(device)
        per_step = (time.monotonic() - t1) / (first - 1)
        t2 = time.monotonic()
        evaluate(model, data)
        sync(device)
        ev = time.monotonic() - t2
        projected = overhead + cold + warm + 1.25 * ((steps - 1) * per_step + 4 * ev)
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
                losses.append(step(model, opt, data, k - 1))
            if k in (steps // 2, steps):
                score = evaluate(model, data)
                successes = sum(score[v]["shallow"][0] for v in ("identity", "hidden"))
                arm["checkpoints"].append({"step": k, "hits": successes, "metrics": score})
                if successes > best:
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
    r = fs.start(**args, study="ig-shallow", source=__file__, smoke_seed=SMOKE, formal_seed=SEED)
    files = [
        Path(__file__).with_name(k + ".py")
        for k in ("ig_task", "reset_joint", "reset_cpu", "reset_ladder", "reset_maps")
    ]
    r.update(
        outcome="INCOMPLETE",
        device="cpu" if smoke else torch.cuda.get_device_name(0),
        pins={Path(p).name: fs.sha(p) for p in [cells.__file__, batches.__file__, *files]},
    )
    signal.signal(signal.SIGALRM, expired)
    try:
        lock_time(LIMIT)
        screen(r, out, device, smoke, start)
        r.update(complete=True, outcome="SMOKE" if smoke else "DIAGNOSTIC")
    except (TimeoutError, subprocess.TimeoutExpired, torch.cuda.OutOfMemoryError) as exc:
        r["reason"] = str(exc)
    except Exception as exc:
        r.update(reason=str(exc), outcome="INVALID")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        r["wall_s"] = time.monotonic() - start
        fs.save(out, r)
    return 0 if r["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
