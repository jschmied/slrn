"""Receipt-gated inference for the pinned Stage 1 L-orth checkpoints."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import frozen_study as fs
from . import i035d as d
from . import orth_validation as val

ARCHIVE = d.o.ROOT / "docs/results/i035d-2026-12-31/accuracy.json"
DIGEST = "a18e6553cad02462f7c23e48b6a210c02d2e95ad04f7d18422bc28179616a7db"
DEPTHS = (1, 16, 64, 256)
BATCHES = (1, 16, 128)
SCHEMA = "slrn.t2.structured.v1"


def identity(pins, device):
    return d.identity(
        {
            **pins,
            "models": fs.sha(d.o.mod.__file__),
            "preflight": fs.sha(d.o.pre.__file__),
            "runner": fs.sha(d.__file__),
            "helper": fs.sha(fs.__file__),
            "inference": fs.sha(__file__),
            "replay": fs.sha(Path(__file__).with_name("t2_replay.py")),
        },
        str(device),
    )


def cell_pass(cell, batch, work):
    stats = cell["maxima"]
    if not (
        cell["paths"] == (512 if batch == 128 else batch)
        and stats["skew"] == stats["instrument"] == 0
        and 0 <= stats["structured_gap"] <= 1e-5
        and 0 <= stats["structured_orth"] <= 1e-4
    ):
        return False
    if work == "fresh":
        sep = cell["distinguishability"]
        if not 0 <= sep["structured"]["collapsed"] <= sep["native"]["collapsed"] <= batch:
            return False
    if set(cell["metrics"]) != {str(i) for i in DEPTHS}:
        return False
    for g in cell["metrics"].values():
        if not (
            g["quality"]
            and g["parity"]
            and math.isfinite(g["max_abs"])
            and 0 <= g["zeros"] <= g["native_zeros"] <= cell["paths"]
        ):
            return False
        for view in ("SU2", "SO3"):
            base = g["native_p95"][view]
            truth = g["truth_p95"][view]
            if not (
                0 <= base <= 180
                and 0 <= truth <= 180
                and truth - base <= 0.1
                and (base > 10 or truth <= 10)
                and 0 <= g["vs_native_p95"][view] <= 0.1
            ):
                return False
    return True


def grid_pass(cells):
    if len(cells) != len(d.o.FIT_SEEDS) * len(BATCHES) * len(d.WORK):
        return False
    for sd in d.o.FIT_SEEDS:
        for b in BATCHES:
            for work in d.WORK:
                cell = cells.get(f"{val.T2}/{sd}/{b}/{work}")
                if not cell or not cell["passed"] or not cell_pass(cell, b, work):
                    return False
    return True


def accepted(path, digest, signature):
    """Treat unavailable, unpinned, malformed or stale receipts as native-only."""
    if not path or not digest:
        return False
    try:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            return False
        r = json.loads(raw)
        return bool(
            r["schema"] == SCHEMA
            and r["mode"] == "formal"
            and r["complete"] is True
            and r["passed"] is True
            and r["dispatcher"].strip()
            and r["accuracy_sha256"] == DIGEST
            and r["identity"] == signature
            and signature["hardware"] == "NVIDIA GB10"
            and signature["device"].startswith("cuda:")
            and r["controls_passed"] is True
            and grid_pass(r["cells"])
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


class _Structured:
    """I-035d faithful matrix path only. Keep the learned MLP and the state cast."""

    def __init__(self, model, device):
        self.model = model
        self.basis = torch.as_tensor(
            np.vstack((d.o.E_L, d.o.E_R)), device=device, dtype=torch.float32
        ).reshape(6, 16)
        self.eye = torch.eye(4, device=device, dtype=torch.float32)

    def matrix(self, action):
        a = d.assemble(self.model, self.model.op_enc(action))
        return d.closed(d.factors(a, self.basis), self.basis, self.eye)

    def apply(self, q, state):
        return self.model._cast_state(val.mv(q, state))


class _Runner:
    def __init__(self, model, device, enabled):
        self._model = model
        self._device = device
        self._candidate = _Structured(model, device) if enabled else None

    def path(self, batch, depth):
        ok = (
            self._candidate is not None
            and batch in BATCHES
            and 1 <= depth <= 256
            and torch.get_float32_matmul_precision() == "highest"
            and not torch.is_autocast_enabled("cuda")
        )
        return "structured" if ok else "native"

    @torch.inference_mode()
    def __call__(self, starts, actions):
        """Decode one complete batch. Actions have shape [batch, depth, action_dim]."""
        s = torch.as_tensor(starts, device=self._device, dtype=torch.float32)
        x = torch.as_tensor(actions, device=self._device, dtype=torch.float32)
        fs.check(
            s.ndim == 2 and x.ndim == 3 and len(x) == len(s) > 0 and x.shape[1] > 0, "batch shape"
        )
        use = self.path(len(s), x.shape[1]) == "structured"
        h = self._model.encode_init(s)
        for op in x.unbind(1):
            if use:
                h = self._candidate.apply(self._candidate.matrix(op), h)
            else:
                h = self._model.step_state(h, op)
        return self._model.decode_state(h)


def load_runner(task, checkpoint, device, *, receipt=None, receipt_sha256=None):
    """Load verified weights. Only a pinned full replay can authorize T2 on GB10."""
    fs.check(task in (val.T1, val.T2) and checkpoint in d.o.FIT_SEEDS, "unsupported checkpoint")
    models, pins = val.pinned([task])
    model = models[task][checkpoint].eval().to(device)
    device = next(model.parameters()).device
    enabled = (
        task == val.T2
        and device.type == "cuda"
        and torch.cuda.get_device_name(device) == "NVIDIA GB10"
        and device.index == torch.cuda.current_device()
        and accepted(receipt, receipt_sha256, identity(pins, device))
    )
    return _Runner(model, device, enabled)
