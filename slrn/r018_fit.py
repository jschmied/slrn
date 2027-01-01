"""Shared cache, locked ridge search and single-epoch fit. No evaluation input."""

import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils._python_dispatch import TorchDispatchMode

from . import frozen_study as fs
from . import r018_model as m
from .adapter.stage2_trained_foldback_v2 import experiment as e
from .adapter.stage2_trained_foldback_v2 import inference as inf
from .adapter.stage2_trained_foldback_v2 import protocol as p
from .frozen_study import check


class Trace(TorchDispatchMode):
    """Logical tensor traffic and dense operation equivalents, including backward."""

    def __init__(self):
        super().__init__()
        self.phase = "forward"
        self.count = Counter()
        self.shapes = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func._schema.name.split("::")[-1]
        xs = [x for x in args if isinstance(x, torch.Tensor)]
        ys = [
            x
            for x in (out if isinstance(out, (list, tuple)) else [out])
            if isinstance(x, torch.Tensor)
        ]
        self.count["logical_bytes"] += sum(x.numel() * x.element_size() for x in xs + ys)
        if op in ("mm", "addmm", "bmm", "baddbmm"):
            a, b = xs[-2:]
            self.count[self.phase] += 2 * a.numel() * b.size(-1)
            self.shapes[str((self.phase, op, tuple(a.shape), tuple(b.shape)))] += 1
        elif "_attention" in op and ("flash" in op or "efficient" in op or "cudnn" in op):
            back = "backward" in op
            q, k = xs[1:3] if back else xs[:2]
            self.shapes[str((self.phase, op, tuple(q.shape), tuple(k.shape)))] += 1
            self.count["attention"] += (10 if back else 4) * q.numel() * k.size(-2)
        elif op == "_linalg_solve_ex":
            n = xs[0].size(-1)
            self.count["ridge"] += int(2 * n**3 / 3 + 2 * n * xs[1].numel())
        elif op in (
            "add",
            "add_",
            "sub",
            "mul",
            "mul_",
            "div",
            "div_",
            "sqrt",
            "rsqrt",
            "exp",
            "log",
            "pow",
            "neg",
            "lerp_",
            "addcmul_",
            "addcdiv_",
            "sum",
            "mean",
            "gelu",
            "gelu_backward",
            "silu",
            "silu_backward",
            "_softmax",
            "_log_softmax",
        ):
            self.count["scalar_equivalents"] += max([x.numel() for x in xs + ys], default=0)
        return out

    def report(self):
        return {
            "counts": dict(self.count),
            "shapes": dict(self.shapes),
            "flops": sum(v for k, v in self.count.items() if k != "logical_bytes"),
        }


class Clock:
    def __init__(self, lm):
        self.cuda = lm.device.type == "cuda"

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            self.a, self.b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            self.a.record()
        self.t = time.perf_counter()
        self.cpu = time.process_time()
        return self

    def __exit__(self, *args):
        if self.cuda:
            self.b.record()
            torch.cuda.synchronize()
        self.cost = {
            "wall": time.perf_counter() - self.t,
            "cpu": time.process_time() - self.cpu,
            "gpu_ms": self.a.elapsed_time(self.b) if self.cuda else 0.0,
        }


def top(y):
    a, b = y.float().topk(2, dim=-1)
    check(torch.isfinite(y).all() and (a[..., 0] > a[..., 1]).all(), "nonfinite or tied winner")
    return b[..., 0]


@torch.no_grad()
def sender(lm, recon, rows, h1="h1", donors="donors"):
    keys = list(dict.fromkeys(tuple(w) for row in rows for w in row[donors]))
    lut = {w: j for j, w in enumerate(keys)}
    values = recon(inf.extract_short_donors(lm, keys, depth=10, slot=8)).bfloat16()
    index = torch.tensor([[lut[tuple(w)] for w in row[donors]] for row in rows], device=lm.device)
    taps = inf.extract_hop1_taps(
        lm,
        [r[h1] for r in rows],
        taps=(26, 28),
        in_depth=10,
        donor_slots=values[index],
        slot_positions=p.H1_SLOTS,
        return_logits=False,
    )["taps"]
    return tuple(taps[k].detach().to(lm.device) for k in (26, 28))


@torch.no_grad()
def prepare(lm, recon, rows, word, micro, valid=False):
    if valid:
        for key in ("h1", "copy", "sem"):
            for j in range(0, len(rows), micro):
                enc = inf.encode_h2_batch(lm, [r[key] for r in rows[j : j + micro]], depth=10)
                args = enc["h"], enc["logits"]
                receipt = (
                    inf.check_h1_self_patch_receipt(lm, *args, p.H1_SLOTS)
                    if key == "h1"
                    else inf.check_h2_self_patch_receipt(lm, *args)
                )
                check(receipt["passed"], "self patch " + key)
    return dict(
        taps=sender(lm, recon, rows),
        gold=torch.tensor([r["gold"] for r in rows], device=lm.device),
        target=inf.extract_target_prefixes(lm, [r["target"] for r in rows], depth=10, slot=44),
        teacher=inf.extract_sem_teacher_states(lm, [r["teacher"] for r in rows]).to(lm.device),
        **{k: m.cache(lm, [r[k] for r in rows], word, micro) for k in ("copy", "sem")},
    )


def batch(data, idx, key):
    x, r, i = data[key]
    return x[i[idx]], r[i[idx]]


def send(arm, data, idx):
    return arm.bridge(*(h[idx] for h in data["taps"]))


@torch.no_grad()
def validate(lm, arm, data, micro, wrong=False):
    arm.eval()
    z = send(arm, data, slice(None))
    if wrong:
        z = z.view(-1, 4, z.size(1)).roll(-1, 1).reshape_as(z)
    logits = []
    for j in range(0, len(z), micro):
        idx = slice(j, j + micro)
        x, r = batch(data, idx, "copy")
        logits.append(m.receive(lm, arm, x, z[idx], r)[1])
    return torch.cat(logits)


@torch.no_grad()
def ridge(lm, tr, va, seeds, micro):
    arm = m.Arm("B", lm.config.hidden_size, seeds[0], seeds[-1]).to(lm.device)
    u = m.bridge.encode_dual_init_fp64(*(x.cpu() for x in tr["taps"]))
    choices = []
    best = None
    for lam in p.RIDGE_LAMBDAS:
        weights = m.bridge.fit_centered_ridge_fp64(u, tr["target"].cpu(), lam)
        arm.bridge.set_ridge_weights(*weights)
        loss = F.cross_entropy(validate(lm, arm, va, micro), va["gold"]).item()
        check(math.isfinite(loss), "ridge loss")
        choices.append((loss, lam))
        if best is None or (loss, lam) < best:
            best = loss, lam
            init = weights
    return init, choices


def update(lm, arm, tr, idx, opt, micro, step, trace):
    arm.train()
    lr = 0.0003 * e._lr_multiplier(step, 1500, 75)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for ix in idx.split(micro):
        trace.phase = "forward"
        z = send(arm, tr, ix)
        y = tr["target"][ix].float()
        lcos = (1 - F.cosine_similarity(z, y)).mean()
        lmse = ((z - y).square().sum(-1) / y.square().sum(-1).clamp_min(1e-12)).mean()
        x, r = batch(tr, ix, "copy")
        ce = F.cross_entropy(m.receive(lm, arm, x, z, r)[1], tr["gold"][ix])
        x, r = batch(tr, ix, "sem")
        h, logits = m.receive(lm, arm, x, z, r)
        sem = inf.compute_sem_distill_loss(lm, h, logits, tr["teacher"][ix])[0]
        loss = (lcos + lmse + 0.25 * (ce + sem)) * len(ix) / 64
        trace.phase = "backward"
        loss.backward()
        total += loss.detach()
    trace.phase = "optimizer"
    check(
        all(x.grad is not None for x in arm.parameters())
        and all(x.grad is None for x in lm.parameters()),
        "unexpected gradients",
    )
    norm = torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0, error_if_nonfinite=True)
    check(torch.isfinite(total), "loss")
    opt.step()
    return {"lr": lr, "loss": total.item(), "norm": norm.item()}


def restore(lm, name, seeds, out, hashes):
    arm = m.Arm(name, lm.config.hidden_size, seeds[0], seeds[-1])
    for key, h in hashes.items():
        path = out / f"{name}-{key}.safetensors"
        check(fs.sha(path) == h, "checkpoint")
        getattr(arm, key).load_state_dict(load_file(path), strict=True)
    return arm.eval().to(lm.device)


def fit(lm, name, tr, va, seeds, init, micro, out, smoke, guard):
    arm = m.Arm(name, lm.config.hidden_size, seeds[0], seeds[-1]).to(lm.device)
    arm.bridge.set_ridge_weights(*init)
    params = {k: list(x.shape) for k, x in arm.named_parameters()}
    gen = torch.Generator().manual_seed(seeds[2])
    order = torch.randperm(len(tr["gold"]), generator=gen).view(-1, 64).to(lm.device)
    n = 10 if smoke else 125
    check(len(order) == n, "updates")
    opt = torch.optim.AdamW(
        arm.parameters(), lr=0.0003, betas=(0.9, 0.999), weight_decay=0.05, foreach=False
    )
    torch.manual_seed(seeds[1])
    curve = []
    trace = Trace()
    from contextlib import nullcontext

    for step in range(-2 if smoke else 0, n):
        guard()
        with Clock(lm) as c, trace if step == (-1 if smoke else 1) else nullcontext():
            row = update(lm, arm, tr, order[step], opt, micro, max(step, 0), trace)
        curve.append(dict(step=step, **row, **c.cost))
    guard()
    del opt
    with Clock(lm) as verification, Trace() as vt:
        orig = validate(lm, arm, va, micro)
        hashes = {}
        for key in ["bridge", "low"] if name == "L" else ["bridge"]:
            part = getattr(arm, key)
            check(all(torch.isfinite(x).all() for x in part.parameters()), "parameters finite")
            path = out / f"{name}-{key}.safetensors"
            save_file(part.state_dict(), path)
            hashes[key] = fs.sha(path)
        del arm
        arm = restore(lm, name, seeds, out, hashes)
        y = validate(lm, arm, va, micro)
        wrong = validate(lm, arm, va, micro, True)
        check(
            torch.equal(y, orig)
            and torch.equal(wrong, y.view(-1, 4, y.size(-1)).roll(-1, 1).reshape_as(y)),
            "reload or reorder",
        )
        gold = va["gold"]
        a, b = top(y), top(wrong)
        ok = int((a == gold).sum()) >= 80 and int((b == gold).sum()) < 16
    steady = [row["wall"] for row in curve if row["step"] >= (0 if smoke else 2)]
    return {
        "hashes": hashes,
        "params": params,
        "curve": curve,
        "order": order.tolist(),
        "trace": trace.report(),
        "verification": verification.cost,
        "validation_trace": vt.report(),
        "steady": float(np.median(steady)),
        "p90": float(np.quantile(steady, 0.9, method="higher")),
        "valid": ok,
        "gold": gold.tolist(),
        "pred": a.tolist(),
        "wrong": b.tolist(),
    }
