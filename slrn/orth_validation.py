"""Shared validation-only inputs and checkpoint pins for I-035c/d."""

from pathlib import Path

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i035o as o
from slrn.frozen_study import check

T1 = "T1_SO2"
T2 = "T2_SU2"
ARM = "L-orth"


def pinned(tasks):
    models = {}
    pins = {"validation_sha256": fs.sha(__file__), "audit_sha256": fs.sha(o.__file__)}
    for task in tasks:
        arm = o.pinned_inputs(task)["arms"][ARM]
        models[task] = {}
        pins[task] = {}
        for seed in o.FIT_SEEDS:
            item = arm["checkpoints"][seed]
            model = o.load(Path(item["path"]), ARM, task, arm["arch_id"], arm["spec"])
            spec = o.SELECTED[task, ARM]
            check(
                model.d == spec["d"]
                and model.state_bits == spec["state_bits"]
                and model.init_enc.bias is not None
                and model.dec.bias is not None,
                "architecture",
            )
            models[task][seed] = model
            pins[task][str(seed)] = item["sha256"]
    return models, pins


def valid(task, x):
    check(
        task in (T1, T2) and x.shape[-1] == (1 if task == T1 else 3) and np.isfinite(x).all(),
        "input",
    )
    for a in (x, x.astype(np.float32).astype(float)):
        cls = (
            o.pre.classify_t1_op(a[..., 0])
            if task == T1
            else o.pre.classify_t2_quat(o.pre.lift_su2(a))
        )
        check((cls == 1).all(), "outside validation split")


def draw(task, rng, shape):
    x = (
        o.pre.sample_t1_ops(rng, "val", shape)[..., None]
        if task == T1
        else o.pre.sample_t2_ops(rng, "val", shape)[0]
    )
    valid(task, x)
    return x


def starts(task, rng, n):
    if task == T1:
        return o.pre.so2_vec(rng.uniform(0, 2 * np.pi, n))
    return o.pre.sample_haar_su2(rng, (n,))


def truth(task, s, x):
    valid(task, x)
    ys = [s]
    for op in x.swapaxes(0, 1):
        ys.append(
            o.pre.so2_rotate(ys[-1], op[:, 0])
            if task == T1
            else o.pre.quat_mul(o.pre.lift_su2(op), ys[-1])
        )
    return np.stack(ys)


def signed(actual, target):
    cross = target[..., 0] * actual[..., 1] - target[..., 1] * actual[..., 0]
    return np.degrees(np.arctan2(cross, (actual * target).sum(-1)))


def fp(x):
    return torch.as_tensor(x, dtype=torch.float32)


def mv(q, h):
    return torch.bmm(q, h.unsqueeze(-1)).squeeze(-1)
